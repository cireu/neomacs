//! 主线程视口级富渲染资产采集与解析器（零 GC 根输出至 [`WindowRenderAssets`]）。
//!
//! 职责边界：
//! - 仅在主线程针对当前可见视口 `[start_byte, demand_end_byte]`（及 chrome 行字符串）解析活体 Lisp `Value`；
//! - 产出 100% `Send + Sync`、零 GC 根的 [`WindowRenderAssets`] 与 [`RichSegment`] 序列；
//! - 后台 Rayon `BodyView` 排版线程全程无锁、不接触任何 GC 堆即可完成完整 Overlay、图片/切片/动图、
//!   `(space :align-to ...)`（Transient 多列对齐）、匿名 Face、精确多字体/CJK/Nerd Font 字宽、
//!   `line-prefix`/`wrap-prefix`、`buffer-invisibility-spec` 与行号槽渲染。

use std::collections::HashMap;
use std::hash::{Hash, Hasher};
use std::sync::Arc;

use neomacs_display_protocol::face::{BasicFaceId, Face, FrameFaceMap};
use neomacs_display_protocol::font::{CharFontTable, ResolvedFontTable};
use neomacs_display_protocol::frame_glyphs::FringeSide;
use neomacs_display_protocol::types::{Color, FaceId, ImageId, Rect};
use neomacs_display_protocol::{
    ImageFaceFont, ImageGlyphPresentation, ImageSourceRect, PlatformColorMap,
};
use neovm_core::buffer::position::{CharLen, CharPos0};
use neovm_core::buffer::{BufferId, BufferSnapshot, EmacsBytePos, EmacsByteRange};
use neovm_core::emacs_core::eval::Context;
use neovm_core::emacs_core::image_catalog::{ImageLookup, ImageScaleEnvironment};
use neovm_core::emacs_core::intern::intern;
use neovm_core::emacs_core::invisibility::{Invisibility, text_prop_means_invisible};
use neovm_core::emacs_core::plist::plist_get;
use neovm_core::emacs_core::value::{Value, get_string_text_properties_table_for_value};
use neovm_core::window::WindowId;
use rustc_hash::{FxHashMap, FxHashSet, FxHasher};

use crate::display_item::DisplayLength;
use crate::display_pixel_calc::{
    PixelCalcContext, PixelCalcImageInputs, PixelCalcImageSizes, calc_pixel_width_or_height,
};
use crate::display_property::{
    DisplayMediaReplacementProperty, DisplayPropertyObject, DisplayPropertyTarget,
    DisplayReplacementProperty, ParsedDisplaySpace, ParsedDisplaySpaceWidth,
    classify_display_property_at,
};
use crate::display_row::face_state::resolved_display_row_face;
use crate::display_spec::{
    DisplayFringeSide, DisplayImageAscentPolicy, DisplayImageDimensionEnvironment,
    DisplayImageMargin, DisplayImageSliceSpec, parse_display_image_layout_with_colors,
};
use crate::display_when::{DisplayWhenConditions, DisplayWhenLookup};
use crate::font::metrics::{
    FontMetrics, FontMetricsService, RealizedFaceFontSelection, image_font_for_face,
    realize_face_map_primary_fonts,
};
use crate::neovm_bridge::{FaceResolver, ResolvedFace, visible_display_value};
use crate::types::SharedImageCatalog;

use super::body_view::{
    BodyStyleEntry, BodyStylePalette, ByteRangeSegments, ByteRangeStyle, InvisibleByteRange,
    LineNumberConfig, PointAffix, ResolvedDisplayItem, ResolvedFringeMark, ResolvedImageRun,
    ResolvedSpaceSpec, RichSegment, WindowRenderAssets,
};

/// 每个已注册 `FaceId` 的字体选择元数据（用于按需实测该 Face 下的字符字宽与图片字体上下文）。
#[derive(Clone, Debug)]
pub(crate) struct CachedFaceFontSpec {
    pub(crate) family: Arc<str>,
    pub(crate) weight: u16,
    pub(crate) italic: bool,
    pub(crate) font_size: f32,
    pub(crate) char_width: f32,
    pub(crate) line_height: f32,
    pub(crate) ascent: f32,
    pub(crate) differs_from_default: bool,
}

/// 帧级缓存中供资产采集器复用的可变状态。
pub(crate) struct FrameFaceRegistry {
    pub(crate) palette: Arc<BodyStylePalette>,
    pub(crate) faces: FrameFaceMap,
    pub(crate) fonts: ResolvedFontTable,
    pub(crate) char_fonts: CharFontTable,
    pub(crate) default_resolved: ResolvedFace,
    pub(crate) default_metrics: FontMetrics,
    pub(crate) default_image_font: Option<ImageFaceFont>,
    pub(crate) next_dynamic_face_id: u32,
    /// 匿名 plist / 列表 Face 缓存（`Value::bits() -> BodyStyleEntry`）。
    pub(crate) extra_face_cache: FxHashMap<u64, BodyStyleEntry>,
    /// 组合样式指纹缓存（避免重复分配相同的动态 FaceId）。
    pub(crate) dynamic_style_dedup: FxHashMap<u64, BodyStyleEntry>,
    /// 按 `FaceId` 缓存字体选择与度量。
    pub(crate) face_font_specs: FxHashMap<FaceId, CachedFaceFontSpec>,
    /// 异字体/缩放 Face 的 ASCII 0..128 实测字宽缓存。
    pub(crate) face_ascii_advances: FxHashMap<FaceId, [f32; 128]>,
    /// 跨帧持久化的 `(FaceId, char) -> advance_px` 实测缓存（稳态帧零重复测字）。
    pub(crate) measured_char_advances: FxHashMap<(FaceId, char), f32>,
    /// 跨帧持久化的非 ASCII 回退字形垂直度量 `(FaceId, char) -> Option<(ascent, descent)>`。
    pub(crate) measured_char_verticals: FxHashMap<(FaceId, char), Option<(f32, f32)>>,
    /// 已全部登记过 ASCII 字符位掩码的 Face。
    pub(crate) known_ascii_masks: FxHashMap<FaceId, [u64; 2]>,
    pub(crate) known_non_ascii: FxHashSet<(FaceId, char)>,
}

impl FrameFaceRegistry {
    #[inline]
    pub(crate) fn pixel_to_color(pixel: u32) -> Color {
        Color::from_pixel(pixel)
    }

    /// 构造单个 [`BodyStyleEntry`]，并为异字体/异字号 Face 实测其真实 [`FontMetrics`]（无字体服务时等比缩放回退）。
    pub(crate) fn build_style_entry(
        &mut self,
        fid: FaceId,
        resolved: &ResolvedFace,
        explicit_fg: bool,
        explicit_bg: bool,
        font_metrics: Option<&mut FontMetricsService>,
    ) -> BodyStyleEntry {
        let def_family = if self.default_resolved.font_family.is_empty() {
            "monospace"
        } else {
            self.default_resolved.font_family.as_ref()
        };
        let family = if resolved.font_family.is_empty() {
            def_family
        } else {
            resolved.font_family.as_ref()
        };
        let weight = resolved.font_weight;
        let italic = resolved.font_slant.is_italic();
        let def_size = if font_metrics.is_some() {
            self.palette.font_size.max(6.0)
        } else {
            self.palette.font_size.max(1.0)
        };
        let fsize = if resolved.font_size.is_finite() && resolved.font_size > 0.0 {
            if font_metrics.is_some() {
                resolved.font_size.max(6.0)
            } else {
                resolved.font_size.max(1.0)
            }
        } else {
            def_size
        };
        let differs = family != def_family
            || weight != self.default_resolved.font_weight
            || italic != self.default_resolved.font_slant.is_italic()
            || (fsize - def_size).abs() > 0.25;

        let mut font_metrics = font_metrics;
        let metrics = if differs {
            if let Some(fm) = font_metrics.as_deref_mut() {
                fm.font_metrics(family, weight, italic, fsize)
            } else {
                let scale = (fsize / def_size.max(1.0)).max(0.1);
                let mut m = self.default_metrics;
                m.char_width = (self.palette.char_width * scale).max(1.0);
                m.line_height = (self.palette.line_height * scale).max(1.0);
                m.ascent = (self.palette.ascent * scale).clamp(0.0, m.line_height);
                m.descent = (m.line_height - m.ascent).max(0.0);
                m
            }
        } else {
            self.default_metrics
        };

        let proto: Face = resolved_display_row_face(fid, resolved, Some(metrics)).render_face();
        self.faces.insert(fid, proto);

        let cw = metrics.char_width.max(1.0);
        let lh = if differs {
            metrics.line_height.max(1.0)
        } else {
            self.palette.line_height.max(1.0)
        };
        let asc = if differs {
            if metrics.ascent > 1.0 && metrics.ascent < lh {
                metrics.ascent
            } else {
                (lh * 0.78).max(1.0)
            }
        } else {
            self.palette.ascent.max(1.0)
        };

        self.face_font_specs.insert(
            fid,
            CachedFaceFontSpec {
                family: Arc::from(family),
                weight,
                italic,
                font_size: fsize,
                char_width: cw,
                line_height: lh,
                ascent: asc,
                differs_from_default: differs,
            },
        );
        if differs && !self.face_ascii_advances.contains_key(&fid) {
            let mut tbl = if let Some(fm) = font_metrics.as_deref_mut() {
                fm.fill_ascii_widths(family, weight, italic, fsize)
            } else {
                [cw; 128]
            };
            for w in &mut tbl {
                if !w.is_finite() || *w <= 0.0 {
                    *w = cw;
                }
            }
            self.face_ascii_advances.insert(fid, tbl);
        }

        let fg = Self::pixel_to_color(resolved.fg);
        let bg = Self::pixel_to_color(resolved.bg);
        let has_fg = explicit_fg || resolved.fg != self.default_resolved.fg;
        let has_bg = explicit_bg || resolved.bg != self.default_resolved.bg;
        let box_color = if resolved.box_type != 0 {
            Some(Self::pixel_to_color(resolved.box_color))
        } else {
            None
        };
        let box_width = if resolved.box_type != 0 {
            resolved.box_line_width.gnu_value().unsigned_abs().max(1) as f32
        } else {
            0.0
        };
        let underline_color = if resolved.underline_style != 0 && resolved.underline_color != 0 {
            Some(Self::pixel_to_color(resolved.underline_color))
        } else {
            None
        };

        BodyStyleEntry {
            face_id: fid,
            fg,
            bg,
            has_fg,
            has_bg,
            has_font: differs,
            bold: weight >= 700,
            italic,
            underline: resolved.underline_style != 0,
            underline_style: resolved.underline_style,
            underline_color,
            strike_through: resolved.strike_through,
            overline: resolved.overline,
            extend: resolved.extend,
            box_color,
            box_width,
            font_size: if differs { fsize } else { 0.0 },
            line_height: if differs { lh } else { 0.0 },
            ascent: if differs { asc } else { 0.0 },
            char_width: if differs { cw } else { 0.0 },
            raise_px: 0.0,
            space_width_factor: 1.0,
        }
    }

    /// 解析任意 Lisp `face` 值（命名符号、匿名 plist、列表 Face），按需注册动态 `FaceId` 与主字体。
    pub(crate) fn resolve_or_register_face(
        &mut self,
        face_val: Value,
        base_face: &ResolvedFace,
        resolver: &FaceResolver,
        font_metrics: Option<&mut FontMetricsService>,
        newly_registered: &mut bool,
    ) -> Option<BodyStyleEntry> {
        if face_val.is_nil() {
            return None;
        }
        let bits = face_val.bits() as u64;
        let is_default_base = base_face.fg == self.default_resolved.fg
            && base_face.bg == self.default_resolved.bg
            && base_face.font_size == self.default_resolved.font_size
            && base_face.font_family == self.default_resolved.font_family;
        if is_default_base {
            if let Some(&hit) = self.palette.by_face_bits.get(&bits) {
                return Some(hit);
            }
            if let Some(&hit) = self.extra_face_cache.get(&bits) {
                return Some(hit);
            }
        }
        let resolved = resolver.resolve_face_value_over(base_face, &face_val)?;
        let dedup_key = hash_resolved_face(&resolved);
        if let Some(&existing) = self.dynamic_style_dedup.get(&dedup_key) {
            if is_default_base {
                self.extra_face_cache.insert(bits, existing);
            }
            return Some(existing);
        }

        let fid = FaceId::new(self.next_dynamic_face_id);
        self.next_dynamic_face_id = self.next_dynamic_face_id.saturating_add(1);
        let explicit_fg = resolved.fg != base_face.fg;
        let explicit_bg = resolved.bg != base_face.bg;
        let entry = self.build_style_entry(fid, &resolved, explicit_fg, explicit_bg, font_metrics);
        self.dynamic_style_dedup.insert(dedup_key, entry);
        if is_default_base {
            self.extra_face_cache.insert(bits, entry);
        }
        *newly_registered = true;
        Some(entry)
    }

    /// 按需实测单个 `(FaceId, char)` 的精确渲染宽度（缓存命中为 O(1)）。
    pub(crate) fn measure_char_advance(
        &mut self,
        face_id: FaceId,
        ch: char,
        font_metrics: Option<&mut FontMetricsService>,
    ) -> f32 {
        let cp = ch as u32;
        if cp < 128 {
            if let Some(tbl) = self.face_ascii_advances.get(&face_id) {
                return tbl[cp as usize];
            }
            return self.palette.ascii_advances[cp as usize];
        }
        if let Some(&w) = self.measured_char_advances.get(&(face_id, ch)) {
            return w;
        }
        let (family, weight, italic, fsize, fallback_cw) = self
            .face_font_specs
            .get(&face_id)
            .map(|s| {
                (
                    Arc::clone(&s.family),
                    s.weight,
                    s.italic,
                    s.font_size,
                    s.char_width,
                )
            })
            .unwrap_or_else(|| {
                let fam = if self.default_resolved.font_family.is_empty() {
                    Arc::from("monospace")
                } else {
                    Arc::from(self.default_resolved.font_family.as_ref())
                };
                (
                    fam,
                    self.default_resolved.font_weight,
                    self.default_resolved.font_slant.is_italic(),
                    self.palette.font_size,
                    self.palette.char_width,
                )
            });
        let raw = font_metrics
            .map(|fm| fm.char_width(ch, &family, weight, italic, fsize))
            .unwrap_or(0.0);
        let adv = if raw.is_finite() && raw > 0.0 {
            raw
        } else {
            self.palette.char_advance(ch).max(fallback_cw)
        };
        self.measured_char_advances.insert((face_id, ch), adv);
        adv
    }

    /// 按需实测单个非 ASCII `(FaceId, char)` 回退字体的垂直度量 `(ascent, descent)`（跨帧缓存 O(1) 命中）。
    pub(crate) fn measure_char_vertical(
        &mut self,
        face_id: FaceId,
        ch: char,
        font_metrics: Option<&mut FontMetricsService>,
    ) -> Option<(f32, f32)> {
        if (ch as u32) < 128 {
            return None;
        }
        let font_metrics = font_metrics?;
        if let Some(&hit) = self.measured_char_verticals.get(&(face_id, ch)) {
            return hit;
        }
        let (family, weight, italic, fsize, base_asc, base_lh) = self
            .face_font_specs
            .get(&face_id)
            .map(|s| {
                (
                    Arc::clone(&s.family),
                    s.weight,
                    s.italic,
                    s.font_size,
                    s.ascent,
                    s.line_height,
                )
            })
            .unwrap_or_else(|| {
                let fam = if self.default_resolved.font_family.is_empty() {
                    Arc::from("monospace")
                } else {
                    Arc::from(self.default_resolved.font_family.as_ref())
                };
                (
                    fam,
                    self.default_resolved.font_weight,
                    self.default_resolved.font_slant.is_italic(),
                    self.palette.font_size,
                    self.palette.ascent,
                    self.palette.line_height,
                )
            });
        let selection = RealizedFaceFontSelection::new(&family, weight, italic, fsize);
        let vert = font_metrics
            .vertical_metrics_for_realized_face_char(ch, selection)
            .and_then(|vm| {
                let asc = vm.ascent.max(1.0);
                let desc = (vm.line_height - asc).max(vm.descent).max(1.0);
                let base_desc = (base_lh - base_asc).max(1.0);
                // 仅当回退字体确实比基础行盒更高时记录，避免无谓增大资产表与哈希
                if asc > base_asc + 0.25 || desc > base_desc + 0.25 {
                    Some((asc, desc))
                } else {
                    None
                }
            });
        self.measured_char_verticals.insert((face_id, ch), vert);
        vert
    }

    /// 当有新动态 Face 注册时，增量补齐主字体到 `ResolvedFontTable`。
    pub(crate) fn flush_new_primary_fonts(&mut self, font_metrics: Option<&mut FontMetricsService>) {
        if let Some(fm) = font_metrics {
            realize_face_map_primary_fonts(&mut self.faces, &mut self.fonts, fm);
        }
    }

    pub(crate) fn ensure_default_image_font(
        &mut self,
        font_metrics: Option<&mut FontMetricsService>,
    ) -> Option<ImageFaceFont> {
        if self.default_image_font.is_none() {
            self.default_image_font =
                image_font_for_face(font_metrics, &self.default_resolved).ok();
        }
        self.default_image_font.clone()
    }
}

fn hash_resolved_face(r: &ResolvedFace) -> u64 {
    let mut h = FxHasher::default();
    r.fg.hash(&mut h);
    r.bg.hash(&mut h);
    r.font_family.as_ref().hash(&mut h);
    r.font_weight.hash(&mut h);
    (r.font_slant as u8).hash(&mut h);
    r.font_size.to_bits().hash(&mut h);
    r.underline_style.hash(&mut h);
    r.underline_color.hash(&mut h);
    r.strike_through.hash(&mut h);
    r.overline.hash(&mut h);
    r.extend.hash(&mut h);
    r.box_type.hash(&mut h);
    r.box_color.hash(&mut h);
    r.box_line_width.gnu_value().hash(&mut h);
    h.finish()
}

/// 窗口级图片与 `(space ...)` 求值所需的不可变环境参数。
pub(crate) struct DisplayResolveEnv<'a> {
    pub(crate) evaluator: &'a Context,
    pub(crate) buffer_id: BufferId,
    pub(crate) resolver: &'a FaceResolver,
    pub(crate) catalog: Option<SharedImageCatalog>,
    pub(crate) platform_colors: Arc<PlatformColorMap>,
    pub(crate) image_scale_env: ImageScaleEnvironment,
    pub(crate) frame_fg: u32,
    pub(crate) frame_bg: u32,
    pub(crate) base_pctx: PixelCalcContext,
    pub(crate) default_ascent: f32,
    pub(crate) default_line_h: f32,
    pub(crate) default_char_w: f32,
    pub(crate) default_font_size: f32,
}

/// 采集单个窗口可见视口 `[start_byte, demand_end_byte]` 的全部富渲染资产。
///
/// 快路径：纯 ASCII、无 Overlay、无 `display`/`invisible`/`line-prefix`/`wrap-prefix`/`font-lock-face`/`category`、
/// 无未知匿名 Face 且未开启行号时直接返回 `None`（零堆分配、零 Rayon 额外成本）。
#[allow(clippy::too_many_arguments)]
pub(crate) fn collect_window_render_assets(
    evaluator: &Context,
    registry: &mut FrameFaceRegistry,
    mut font_metrics: Option<&mut FontMetricsService>,
    window_id: WindowId,
    buffer_id: BufferId,
    snap: &BufferSnapshot,
    begv_byte: usize,
    zv_byte: usize,
    start_byte: usize,
    demand_end_byte: usize,
    text_body: Rect,
    left_fringe_w: f32,
    right_fringe_w: f32,
    left_margin_w: f32,
    right_margin_w: f32,
    fringes_outside_margins: bool,
    point_byte: usize,
    image_scale_env: ImageScaleEnvironment,
    frame_window_system: Option<String>,
    font_sizing: crate::font::sizing::FontSizing,
    near_same_threshold: i64,
    line_number_style: BodyStyleEntry,
    line_number_current_style: BodyStyleEntry,
) -> Option<Arc<WindowRenderAssets>> {
    let buf = evaluator.edit.buffers.get(buffer_id)?;
    let total_bytes = snap.total_bytes();
    let begv_b = begv_byte.min(total_bytes);
    let zv_b = zv_byte.min(total_bytes).max(begv_b);
    let start_b = start_byte.clamp(begv_b, zv_b);
    let end_b = demand_end_byte.clamp(start_b, zv_b);

    // 1. 行号配置检测（display-line-numbers）
    let lnum_sym = intern("display-line-numbers");
    let lnum_mode_code = visible_display_value(evaluator, buffer_id, lnum_sym)
        .filter(|v| !v.is_nil())
        .map(|v| match v.as_bare_symbol_name() {
            Some("relative") => 2u8,
            Some("visual") => 3u8,
            _ => 1u8,
        })
        .unwrap_or(0u8);
    let line_numbers_cfg = if lnum_mode_code != 0 {
        let visible_lines = snap.text.count_newlines(begv_b, zv_b) + 1;
        let buf_total_lines = if begv_b == 0 && zv_b == total_bytes {
            visible_lines
        } else {
            snap.text.count_newlines(0, total_bytes) + 1
        };
        // 对齐 GNU Emacs 31.1 `src/xdisp.c:25574-25606` (`maybe_produce_line_number`)：
        // 默认以视口底行号 `this_line + window_rows - 1` 计算位数，仅当 `display-line-numbers-width-start`
        // 非 nil 时才按全缓冲行数（或指定阈值）预留宽度；再加上左右各 1 个空格（`+ 2`）。
        let width_start = visible_display_value(
            evaluator,
            buffer_id,
            intern("display-line-numbers-width-start"),
        )
        .filter(|v| !v.is_nil());
        let win_rows = (text_body.height / registry.palette.line_height.max(1.0))
            .ceil()
            .max(1.0) as usize;
        let start_line_0based = snap.text.count_newlines(begv_b, start_b);
        let max_lnum = if let Some(ws) = width_start {
            if let Some(n) = ws.as_fixnum() {
                (n.max(1) as usize).max(start_line_0based + win_rows.saturating_sub(1))
            } else {
                visible_lines
            }
        } else {
            (start_line_0based + win_rows.saturating_sub(1)).max(1)
        };
        let digits = decimal_digits(max_lnum);
        let min_width =
            visible_display_value(evaluator, buffer_id, intern("display-line-numbers-width"))
                .and_then(|v| v.as_fixnum())
                .map(|n| n.max(0) as usize)
                .unwrap_or(0);
        let cols = digits.max(min_width) + 2;
        let char_w = registry.palette.char_width.max(1.0);
        let width_px = (cols as f32) * char_w;
        let pt_b = point_byte.min(zv_b);
        let current_line = snap.text.count_newlines(0, pt_b) + 1;
        let current_line_byte_start = snap.text.prev_newline(pt_b, 0).map_or(0, |nl| nl + 1);
        let current_line_byte_end = snap
            .text
            .next_newline(pt_b, total_bytes)
            .map_or(total_bytes, |nl| nl + 1);
        Some(LineNumberConfig {
            mode: lnum_mode_code,
            width_px,
            current_line,
            total_lines: buf_total_lines,
            current_line_byte_start,
            current_line_byte_end,
            normal_style: line_number_style,
            current_style: line_number_current_style,
        })
    } else {
        None
    };

    // 2. O(1) 特性探测：判断视口是否需要构建 WindowRenderAssets
    let sym_face = Value::symbol("face");
    let sym_font_lock_face = Value::symbol("font-lock-face");
    let sym_display = Value::symbol("display");
    let sym_invisible = Value::symbol("invisible");
    let sym_before_string = Value::symbol("before-string");
    let sym_after_string = Value::symbol("after-string");
    let sym_line_prefix = Value::symbol("line-prefix");
    let sym_wrap_prefix = Value::symbol("wrap-prefix");
    let sym_category = Value::symbol("category");
    let sym_priority = Value::symbol("priority");

    let has_overlays = !buf.overlays().is_empty();
    let has_text_props = !buf.text_props_is_empty();
    let has_display_prop = has_text_props && buf.text_props_has_property_anywhere(sym_display);
    let has_invis_prop = has_text_props && buf.text_props_has_property_anywhere(sym_invisible);
    let has_line_prefix_prop =
        has_text_props && buf.text_props_has_property_anywhere(sym_line_prefix);
    let has_wrap_prefix_prop =
        has_text_props && buf.text_props_has_property_anywhere(sym_wrap_prefix);
    let has_fl_face_prop =
        has_text_props && buf.text_props_has_property_anywhere(sym_font_lock_face);
    let has_category_prop = has_text_props && buf.text_props_has_property_anywhere(sym_category);
    let has_face_prop = has_text_props && buf.text_props_has_property_anywhere(sym_face);
    let maybe_non_ascii = !snap.is_all_ascii() && snap.is_multibyte();

    if !has_overlays
        && !has_display_prop
        && !has_invis_prop
        && !has_line_prefix_prop
        && !has_wrap_prefix_prop
        && !has_fl_face_prop
        && !has_category_prop
        && !has_face_prop
        && !maybe_non_ascii
        && line_numbers_cfg.is_none()
    {
        return None;
    }

    // 检查纯 ASCII + 仅含常规命名 face 的极速快路径
    let start_c = if snap.is_all_ascii() || !snap.is_multibyte() {
        start_b
    } else {
        snap.text.byte_to_char(start_b)
    };
    let end_c = if snap.is_all_ascii() || !snap.is_multibyte() {
        end_b
    } else {
        snap.text.byte_to_char(end_b)
    };

    // 预检视口内是否存在未命中调色板的 Face（匿名 plist / 列表）或非默认字体 Face
    let mut viewport_non_default_fids: FxHashSet<FaceId> = FxHashSet::default();
    let mut uncached_face_vals: Vec<Value> = Vec::new();
    if has_face_prop && start_c < end_c {
        let mut c = start_c;
        while c < end_c {
            let (val_opt, _, run_end) = buf.get_property_run_at_char_pos(CharPos0::new(c), sym_face);
            if let Some(val) = val_opt
                && !val.is_nil()
            {
                let bits = val.bits() as u64;
                if let Some(st) = registry.palette.by_face_bits.get(&bits) {
                    if registry
                        .face_font_specs
                        .get(&st.face_id)
                        .is_some_and(|spec| spec.differs_from_default)
                    {
                        viewport_non_default_fids.insert(st.face_id);
                    }
                } else {
                    uncached_face_vals.push(val);
                }
            }
            let next_c = run_end.get();
            if next_c <= c {
                break;
            }
            c = next_c;
        }
    }

    // 检查视口内是否有实质 Overlay（范围覆盖 + 末位零宽 overlay）
    let mut raw_overlays: Vec<Value> = if has_overlays {
        let mut ovs = buf
            .overlays()
            .overlays_in_emacs_byte_range(EmacsByteRange::new(
                EmacsBytePos::new(start_b),
                EmacsBytePos::new(end_b),
            ));
        // 补充精确落在 end_b 的零宽 overlay 或起点在 end_b 的 overlay（如 EOB 提示条）
        let at_end = buf
            .overlays()
            .overlays_at_emacs_byte_pos(EmacsBytePos::new(end_b));
        for ov in at_end {
            if !ovs.contains(&ov) {
                ovs.push(ov);
            }
        }
        ovs.into_iter()
            .filter(|&ov| buf.overlays().overlay_applies_to_window(ov, Some(window_id.0)))
            .collect()
    } else {
        Vec::new()
    };

    // 检查视口内是否真正存在非 ASCII 字节
    let mut viewport_has_non_ascii = false;
    if maybe_non_ascii && start_b < end_b {
        let _ = snap.text.for_each_byte_chunk::<()>(start_b, end_b, |chunk| {
            if !chunk.is_ascii() {
                viewport_has_non_ascii = true;
            }
            Ok(())
        });
    }

    if raw_overlays.is_empty()
        && !has_display_prop
        && !has_invis_prop
        && !has_line_prefix_prop
        && !has_wrap_prefix_prop
        && !has_fl_face_prop
        && !has_category_prop
        && uncached_face_vals.is_empty()
        && viewport_non_default_fids.is_empty()
        && !viewport_has_non_ascii
        && line_numbers_cfg.is_none()
    {
        return None;
    }

    // 3. 构造 FaceResolver 与图片/像素求值上下文
    let resolver = FaceResolver::new_with_font_sizing_and_threshold(
        evaluator.face_table(),
        registry.default_resolved.fg,
        registry.default_resolved.bg,
        registry.palette.font_size,
        frame_window_system,
        font_sizing,
        near_same_threshold,
    );
    let catalog = evaluator
        .local_display_host_ref()
        .and_then(|h| h.image_catalog_shared())
        .map(SharedImageCatalog);
    let platform_colors = resolver.platform_colors_arc();

    let lnum_w = line_numbers_cfg.map_or(0.0, |c| c.width_px) as f64;
    let text_area_left = (left_fringe_w + left_margin_w) as f64;
    let left_margin_left = if fringes_outside_margins {
        left_fringe_w as f64
    } else {
        0.0
    };
    let right_margin_left = if fringes_outside_margins {
        text_area_left + text_body.width as f64
    } else {
        text_area_left + text_body.width as f64 + right_fringe_w as f64
    };
    let base_pctx = PixelCalcContext {
        frame_column_width: registry.palette.char_width as f64,
        frame_line_height: registry.palette.line_height as f64,
        frame_res_x: 96.0,
        frame_res_y: 96.0,
        face_font_height: registry.palette.line_height as f64,
        face_font_width: registry.palette.char_width as f64,
        text_area_left,
        text_area_right: text_area_left + text_body.width as f64,
        text_area_width: text_body.width as f64,
        left_margin_left,
        left_margin_width: left_margin_w as f64,
        right_margin_left,
        right_margin_width: right_margin_w as f64,
        left_fringe_width: left_fringe_w as f64,
        right_fringe_width: right_fringe_w as f64,
        fringes_outside_margins,
        scroll_bar_width: 0.0,
        scroll_bar_on_left: false,
        line_number_pixel_width: lnum_w,
        symbol_values: HashMap::new(),
        image_sizes: PixelCalcImageSizes::default(),
    };

    let env = DisplayResolveEnv {
        evaluator,
        buffer_id,
        resolver: &resolver,
        catalog,
        platform_colors,
        image_scale_env,
        frame_fg: registry.default_resolved.fg,
        frame_bg: registry.default_resolved.bg,
        base_pctx,
        default_ascent: registry.palette.ascent,
        default_line_h: registry.palette.line_height,
        default_char_w: registry.palette.char_width,
        default_font_size: registry.palette.font_size,
    };

    // 读取 buffer-invisibility-spec 并计算有界结构哈希
    let invis_spec = visible_display_value(evaluator, buffer_id, intern("buffer-invisibility-spec"))
        .unwrap_or(Value::T);
    let invisibility_spec_hash = hash_lisp_value_bounded(invis_spec);

    let mut assets = WindowRenderAssets {
        scan_start_byte: start_b,
        scan_end_byte: end_b,
        invisibility_spec_hash,
        line_numbers: line_numbers_cfg,
        ..WindowRenderAssets::default()
    };
    let mut newly_registered_faces = false;

    // 预解视口中遇到的匿名/列表文本 Face
    let default_face_clone = registry.default_resolved.clone();
    for fv in uncached_face_vals {
        let bits = fv.bits() as u64;
        if let Some(st) = registry.resolve_or_register_face(
            fv,
            &default_face_clone,
            &resolver,
            font_metrics.as_deref_mut(),
            &mut newly_registered_faces,
        ) {
            if registry
                .face_font_specs
                .get(&st.face_id)
                .is_some_and(|s| s.differs_from_default)
            {
                viewport_non_default_fids.insert(st.face_id);
            }
            assets.extra_faces.insert(bits, st);
        }
    }

    let mut raw_invisible_ranges: Vec<InvisibleByteRange> = Vec::new();

    // 4. 处理全部可见 Overlay（排序遵循 GNU 优先级；支持 category 继承与零宽 overlay）
    if !raw_overlays.is_empty() {
        let mut sorted_ovs: Vec<(Value, usize, usize, (i64, i64))> =
            Vec::with_capacity(raw_overlays.len());
        for ov in raw_overlays.drain(..) {
            let Some(s) = buf.overlays().overlay_start_emacs_byte_pos(ov) else {
                continue;
            };
            let Some(e) = buf.overlays().overlay_end_emacs_byte_pos(ov) else {
                continue;
            };
            let prio = overlay_prop_with_category(evaluator, buf, ov, sym_priority, sym_category)
                .map(parse_overlay_priority)
                .unwrap_or((0, 0));
            sorted_ovs.push((ov, s.get(), e.get(), prio));
        }
        // GNU 规则：priority 升序（叠加时后者优先）；同位置 before/after 按 priority 排列
        sorted_ovs.sort_by(|a, b| a.3.cmp(&b.3).then_with(|| a.1.cmp(&b.1)).then_with(|| b.2.cmp(&a.2)));

        for (ov_order, (ov, ov_start, ov_end, prio)) in sorted_ovs.into_iter().enumerate() {
            let ov_order = ov_order as u32;
            let is_zero_width = ov_start == ov_end;
            // 若 overlay 使用了 `category` 符号，记录该符号 plist 的有界哈希供跨帧变更检测
            if let Some(cat) = buf.overlays().overlay_get_named(ov, sym_category)
                && let Some(sym_name) = cat.as_bare_symbol_name()
            {
                let cat_bits = cat.bits() as u64;
                assets.category_plists.entry(cat_bits).or_insert_with(|| {
                    let plist = evaluator.obarray().symbol_plist_id(intern(sym_name));
                    hash_lisp_value_bounded(plist)
                });
            }
            let direct_face = buf
                .overlays()
                .overlay_get_named(ov, sym_face)
                .filter(|v| !v.is_nil())
                .or_else(|| {
                    buf.overlays()
                        .overlay_get_named(ov, sym_font_lock_face)
                        .filter(|v| !v.is_nil())
                });
            let cat_face = if direct_face.is_none() {
                overlay_category_prop(evaluator, buf, ov, sym_face, sym_category)
                    .filter(|v| !v.is_nil())
                    .or_else(|| {
                        overlay_category_prop(evaluator, buf, ov, sym_font_lock_face, sym_category)
                            .filter(|v| !v.is_nil())
                    })
            } else {
                None
            };
            if let Some(fv) = direct_face {
                let bits = fv.bits() as u64;
                if !registry.palette.by_face_bits.contains_key(&bits)
                    && !assets.extra_faces.contains_key(&bits)
                {
                    if let Some(st) = registry.resolve_or_register_face(
                        fv,
                        &default_face_clone,
                        &resolver,
                        font_metrics.as_deref_mut(),
                        &mut newly_registered_faces,
                    ) {
                        if registry
                            .face_font_specs
                            .get(&st.face_id)
                            .is_some_and(|s| s.differs_from_default)
                        {
                            viewport_non_default_fids.insert(st.face_id);
                        }
                        assets.extra_faces.insert(bits, st);
                    }
                } else if let Some(st) = registry.palette.by_face_bits.get(&bits)
                    && registry
                        .face_font_specs
                        .get(&st.face_id)
                        .is_some_and(|s| s.differs_from_default)
                {
                    viewport_non_default_fids.insert(st.face_id);
                }
            } else if let Some(fv) = cat_face {
                let r_start = ov_start.clamp(begv_b, zv_b);
                let r_end = ov_end.clamp(begv_b, zv_b);
                if !is_zero_width
                    && r_start < r_end
                    && let Some(st) = registry.resolve_or_register_face(
                        fv,
                        &default_face_clone,
                        &resolver,
                        font_metrics.as_deref_mut(),
                        &mut newly_registered_faces,
                    )
                {
                    assets.extra_byte_faces.push(ByteRangeStyle {
                        start_byte: r_start,
                        end_byte: r_end,
                        is_overlay: true,
                        priority: prio,
                        order: ov_order,
                        style: st,
                    });
                }
            }

            if let Some(disp_val) =
                overlay_prop_with_category(evaluator, buf, ov, sym_display, sym_category)
                    .filter(|v| !v.is_nil())
            {
                let dbits = disp_val.bits() as u64;
                if !assets.displays.contains_key(&dbits)
                    && let Some(item) = resolve_display_value(
                        disp_val,
                        DisplayPropertyObject::Buffer,
                        &env,
                        registry,
                        font_metrics.as_deref_mut(),
                        &default_face_clone,
                        &mut newly_registered_faces,
                        0,
                    )
                {
                    assets.displays.insert(dbits, item);
                }
            }

            if let Some(bs) =
                overlay_prop_with_category(evaluator, buf, ov, sym_before_string, sym_category)
                    .filter(|v| v.is_string())
            {
                if ov_start >= start_b && ov_start <= end_b {
                    let segs = flatten_lisp_string_to_segments(
                        bs,
                        &env,
                        registry,
                        font_metrics.as_deref_mut(),
                        &default_face_clone,
                        &mut newly_registered_faces,
                        true,
                        0,
                    );
                    if !segs.is_empty() {
                        assets.point_affixes.push(PointAffix {
                            byte_pos: ov_start,
                            phase: if is_zero_width { 1 } else { 3 },
                            segments: Arc::from(segs),
                        });
                    }
                }
            }

            if let Some(as_val) =
                overlay_prop_with_category(evaluator, buf, ov, sym_after_string, sym_category)
                    .filter(|v| v.is_string())
            {
                if ov_end >= start_b && ov_end <= end_b {
                    let segs = flatten_lisp_string_to_segments(
                        as_val,
                        &env,
                        registry,
                        font_metrics.as_deref_mut(),
                        &default_face_clone,
                        &mut newly_registered_faces,
                        true,
                        0,
                    );
                    if !segs.is_empty() {
                        assets.point_affixes.push(PointAffix {
                            byte_pos: ov_end,
                            phase: if is_zero_width { 2 } else { 0 },
                            segments: Arc::from(segs),
                        });
                    }
                }
            }

            if !is_zero_width {
                // 注意：显式空串 `""` 也必须入表（`segments` 为空），以允许高优先级 overlay
                //（如 `agent-shell-chat-mode` priority=100 `me-label` 的 `line-prefix ""`）
                // 正确屏蔽外层低优先级 overlay 的 `"  "` 缩进！
                // 区间端点统一仅夹紧到 `[begv_b, zv_b]`（不截断到当前扫描窗 `[start_b, end_b]`），
                // 使滚动视口时同一跨界 Overlay 保持完全一致的起止字节坐标。
                if let Some(lp) =
                    overlay_prop_with_category(evaluator, buf, ov, sym_line_prefix, sym_category)
                        .filter(|v| !v.is_nil())
                {
                    let segs = prefix_value_to_segments(
                        lp,
                        &env,
                        registry,
                        font_metrics.as_deref_mut(),
                        &default_face_clone,
                        &mut newly_registered_faces,
                    );
                    let r_start = ov_start.clamp(begv_b, zv_b);
                    let r_end = ov_end.clamp(begv_b, zv_b);
                    if r_start < r_end && (!segs.is_empty() || lp.is_string()) {
                        assets.line_prefixes.push(ByteRangeSegments {
                            start_byte: r_start,
                            end_byte: r_end,
                            is_overlay: true,
                            priority: prio,
                            order: ov_order,
                            segments: Arc::from(segs),
                        });
                    }
                }
                if let Some(wp) =
                    overlay_prop_with_category(evaluator, buf, ov, sym_wrap_prefix, sym_category)
                        .filter(|v| !v.is_nil())
                {
                    let segs = prefix_value_to_segments(
                        wp,
                        &env,
                        registry,
                        font_metrics.as_deref_mut(),
                        &default_face_clone,
                        &mut newly_registered_faces,
                    );
                    let r_start = ov_start.clamp(begv_b, zv_b);
                    let r_end = ov_end.clamp(begv_b, zv_b);
                    if r_start < r_end && (!segs.is_empty() || wp.is_string()) {
                        assets.wrap_prefixes.push(ByteRangeSegments {
                            start_byte: r_start,
                            end_byte: r_end,
                            is_overlay: true,
                            priority: prio,
                            order: ov_order,
                            segments: Arc::from(segs),
                        });
                    }
                }
                if let Some(inv_val) =
                    overlay_prop_with_category(evaluator, buf, ov, sym_invisible, sym_category)
                        .filter(|v| !v.is_nil())
                {
                    assets.has_invisibility_rules = true;
                    let r_start = ov_start.clamp(begv_b, zv_b);
                    let r_end = ov_end.clamp(begv_b, zv_b);
                    if r_start < r_end {
                        match text_prop_means_invisible(inv_val, invis_spec) {
                            Invisibility::Visible => {}
                            Invisibility::Hidden => {
                                raw_invisible_ranges.push(InvisibleByteRange {
                                    start_byte: r_start,
                                    end_byte: r_end,
                                    ellipsis: None,
                                });
                            }
                            Invisibility::HiddenWithEllipsis => {
                                raw_invisible_ranges.push(InvisibleByteRange {
                                    start_byte: r_start,
                                    end_byte: r_end,
                                    ellipsis: Some(Box::from("...")),
                                });
                            }
                        }
                    }
                }
            }
        }
    }

    // 5. 扫描视口内的文本属性（display / invisible / font-lock-face / line-prefix / wrap-prefix / category）
    if start_c < end_c {
        let char_to_byte = |cpos: usize| -> usize {
            if snap.is_all_ascii() || !snap.is_multibyte() {
                cpos.min(total_bytes)
            } else {
                snap.text.char_to_byte(cpos).min(total_bytes)
            }
        };
        let begv_c = if snap.is_all_ascii() || !snap.is_multibyte() {
            begv_b
        } else {
            snap.text.byte_to_char(begv_b)
        };
        let zv_c = if snap.is_all_ascii() || !snap.is_multibyte() {
            zv_b
        } else {
            snap.text.byte_to_char(zv_b)
        };

        if has_display_prop {
            let mut c = start_c;
            while c < end_c {
                let (val_opt, _, run_end) =
                    buf.get_property_run_at_char_pos(CharPos0::new(c), sym_display);
                if let Some(disp_val) = val_opt
                    && !disp_val.is_nil()
                {
                    let dbits = disp_val.bits() as u64;
                    if !assets.displays.contains_key(&dbits)
                        && let Some(item) = resolve_display_value(
                            disp_val,
                            DisplayPropertyObject::Buffer,
                            &env,
                            registry,
                            font_metrics.as_deref_mut(),
                            &default_face_clone,
                            &mut newly_registered_faces,
                            0,
                        )
                    {
                        assets.displays.insert(dbits, item);
                    }
                }
                let next_c = run_end.get();
                if next_c <= c {
                    break;
                }
                c = next_c;
            }
        }

        if has_invis_prop {
            let mut c = start_c;
            while c < end_c {
                let (val_opt, run_start, run_end) =
                    buf.get_property_run_at_char_pos(CharPos0::new(c), sym_invisible);
                let full_start = run_start.get().max(begv_c);
                let full_end = run_end.get().min(zv_c);
                if let Some(inv_val) = val_opt
                    && !inv_val.is_nil()
                    && full_start < full_end
                {
                    assets.has_invisibility_rules = true;
                    match text_prop_means_invisible(inv_val, invis_spec) {
                        Invisibility::Visible => {}
                        Invisibility::Hidden => {
                            raw_invisible_ranges.push(InvisibleByteRange {
                                start_byte: char_to_byte(full_start),
                                end_byte: char_to_byte(full_end),
                                ellipsis: None,
                            });
                        }
                        Invisibility::HiddenWithEllipsis => {
                            raw_invisible_ranges.push(InvisibleByteRange {
                                start_byte: char_to_byte(full_start),
                                end_byte: char_to_byte(full_end),
                                ellipsis: Some(Box::from("...")),
                            });
                        }
                    }
                }
                let next_c = full_end;
                if next_c <= c {
                    break;
                }
                c = next_c;
            }
        }

        if has_fl_face_prop {
            let mut c = start_c;
            while c < end_c {
                let (val_opt, run_start, run_end) =
                    buf.get_property_run_at_char_pos(CharPos0::new(c), sym_font_lock_face);
                let full_start = run_start.get().max(begv_c);
                let full_end = run_end.get().min(zv_c);
                if let Some(fv) = val_opt
                    && !fv.is_nil()
                    && full_start < full_end
                {
                    // `ResolvedPropStyle` 已直接投影 `font_lock_face_bits`，这里只需确保非调色板值
                    // （匿名 plist / 列表 face）登记进 `assets.extra_faces` 并收集异字体 `FaceId`。
                    let bits = fv.bits() as u64;
                    if let Some(st) = registry.palette.by_face_bits.get(&bits) {
                        if registry
                            .face_font_specs
                            .get(&st.face_id)
                            .is_some_and(|s| s.differs_from_default)
                        {
                            viewport_non_default_fids.insert(st.face_id);
                        }
                    } else if !assets.extra_faces.contains_key(&bits)
                        && let Some(st) = registry.resolve_or_register_face(
                            fv,
                            &default_face_clone,
                            &resolver,
                            font_metrics.as_deref_mut(),
                            &mut newly_registered_faces,
                        )
                    {
                        if registry
                            .face_font_specs
                            .get(&st.face_id)
                            .is_some_and(|s| s.differs_from_default)
                        {
                            viewport_non_default_fids.insert(st.face_id);
                        }
                        assets.extra_faces.insert(bits, st);
                    }
                }
                let next_c = full_end;
                if next_c <= c {
                    break;
                }
                c = next_c;
            }
        }

        if has_line_prefix_prop {
            let mut c = start_c;
            while c < end_c {
                let (val_opt, run_start, run_end) =
                    buf.get_property_run_at_char_pos(CharPos0::new(c), sym_line_prefix);
                let full_start = run_start.get().max(begv_c);
                let full_end = run_end.get().min(zv_c);
                if let Some(lp) = val_opt
                    && !lp.is_nil()
                    && full_start < full_end
                {
                    let segs = prefix_value_to_segments(
                        lp,
                        &env,
                        registry,
                        font_metrics.as_deref_mut(),
                        &default_face_clone,
                        &mut newly_registered_faces,
                    );
                    if !segs.is_empty() || lp.is_string() {
                        assets.line_prefixes.push(ByteRangeSegments {
                            start_byte: char_to_byte(full_start),
                            end_byte: char_to_byte(full_end),
                            is_overlay: false,
                            priority: (i64::MIN, i64::MIN),
                            order: 0,
                            segments: Arc::from(segs),
                        });
                    }
                }
                let next_c = full_end;
                if next_c <= c {
                    break;
                }
                c = next_c;
            }
        }

        if has_wrap_prefix_prop {
            let mut c = start_c;
            while c < end_c {
                let (val_opt, run_start, run_end) =
                    buf.get_property_run_at_char_pos(CharPos0::new(c), sym_wrap_prefix);
                let full_start = run_start.get().max(begv_c);
                let full_end = run_end.get().min(zv_c);
                if let Some(wp) = val_opt
                    && !wp.is_nil()
                    && full_start < full_end
                {
                    let segs = prefix_value_to_segments(
                        wp,
                        &env,
                        registry,
                        font_metrics.as_deref_mut(),
                        &default_face_clone,
                        &mut newly_registered_faces,
                    );
                    if !segs.is_empty() || wp.is_string() {
                        assets.wrap_prefixes.push(ByteRangeSegments {
                            start_byte: char_to_byte(full_start),
                            end_byte: char_to_byte(full_end),
                            is_overlay: false,
                            priority: (i64::MIN, i64::MIN),
                            order: 0,
                            segments: Arc::from(segs),
                        });
                    }
                }
                let next_c = full_end;
                if next_c <= c {
                    break;
                }
                c = next_c;
            }
        }

        if has_category_prop {
            let mut c = start_c;
            while c < end_c {
                let (val_opt, run_start, run_end) =
                    buf.get_property_run_at_char_pos(CharPos0::new(c), sym_category);
                let full_start = run_start.get().max(begv_c);
                let full_end = run_end.get().min(zv_c);
                if let Some(cat_sym) = val_opt
                    && let Some(sym_name) = cat_sym.as_bare_symbol_name()
                    && full_start < full_end
                {
                    let sym_id = intern(sym_name);
                    let plist = evaluator.obarray().symbol_plist_id(sym_id);
                    assets
                        .category_plists
                        .entry(cat_sym.bits() as u64)
                        .or_insert_with(|| hash_lisp_value_bounded(plist));
                    if !plist.is_nil() {
                        if let Some(fv) = plist_get(plist, &sym_face).filter(|v| !v.is_nil())
                            && let Some(st) = registry.resolve_or_register_face(
                                fv,
                                &default_face_clone,
                                &resolver,
                                font_metrics.as_deref_mut(),
                                &mut newly_registered_faces,
                            )
                        {
                            assets.extra_byte_faces.push(ByteRangeStyle {
                                start_byte: char_to_byte(full_start),
                                end_byte: char_to_byte(full_end),
                                is_overlay: false,
                                priority: (i64::MIN, i64::MIN),
                                order: 0,
                                style: st,
                            });
                        }
                        if let Some(inv_val) = plist_get(plist, &sym_invisible).filter(|v| !v.is_nil())
                        {
                            assets.has_invisibility_rules = true;
                            match text_prop_means_invisible(inv_val, invis_spec) {
                                Invisibility::Visible => {}
                                Invisibility::Hidden => {
                                    raw_invisible_ranges.push(InvisibleByteRange {
                                        start_byte: char_to_byte(full_start),
                                        end_byte: char_to_byte(full_end),
                                        ellipsis: None,
                                    });
                                }
                                Invisibility::HiddenWithEllipsis => {
                                    raw_invisible_ranges.push(InvisibleByteRange {
                                        start_byte: char_to_byte(full_start),
                                        end_byte: char_to_byte(full_end),
                                        ellipsis: Some(Box::from("...")),
                                    });
                                }
                            }
                        }
                    }
                }
                let next_c = full_end;
                if next_c <= c {
                    break;
                }
                c = next_c;
            }
        }
    }

    // 6. 归并排序 point_affixes、invisible_ranges、extra_byte_faces 与前缀表
    assets
        .point_affixes
        .sort_by(|a, b| a.byte_pos.cmp(&b.byte_pos).then_with(|| a.phase.cmp(&b.phase)));
    assets.invisible_ranges = merge_invisible_ranges(raw_invisible_ranges);
    assets.extra_byte_faces.sort_by_key(|r| r.start_byte);
    assets.line_prefixes.sort_by_key(|r| r.start_byte);
    assets.wrap_prefixes.sort_by_key(|r| r.start_byte);

    // 7. 补齐所有可见异字体 Face 的 ASCII 表与非 ASCII 字符精确字宽（彻底消除 Transient/CJK/图标对齐漂移）
    let mut active_face_ids: FxHashSet<FaceId> = viewport_non_default_fids;
    active_face_ids.insert(FaceId::from(BasicFaceId::Default));
    for st in assets.extra_faces.values() {
        active_face_ids.insert(st.face_id);
    }
    for r in &assets.extra_byte_faces {
        active_face_ids.insert(r.style.face_id);
    }
    if let Some(lnum) = assets.line_numbers {
        active_face_ids.insert(lnum.normal_style.face_id);
        active_face_ids.insert(lnum.current_style.face_id);
    }

    // 收集富文本片段中的非 ASCII 字符和 FaceId
    let mut needed_char_pairs: FxHashSet<(FaceId, char)> = FxHashSet::default();
    let collect_seg_chars = |segs: &[RichSegment],
                             fids: &mut FxHashSet<FaceId>,
                             pairs: &mut FxHashSet<(FaceId, char)>| {
        for seg in segs {
            if let RichSegment::Text { text, style } = seg {
                let fid = style.map_or(FaceId::from(BasicFaceId::Default), |s| s.face_id);
                fids.insert(fid);
                if !text.is_ascii() {
                    for ch in text.chars() {
                        if ch as u32 >= 128 {
                            pairs.insert((fid, ch));
                        }
                    }
                }
            }
        }
    };
    for aff in &assets.point_affixes {
        collect_seg_chars(&aff.segments, &mut active_face_ids, &mut needed_char_pairs);
    }
    for p in &assets.line_prefixes {
        collect_seg_chars(&p.segments, &mut active_face_ids, &mut needed_char_pairs);
    }
    for p in &assets.wrap_prefixes {
        collect_seg_chars(&p.segments, &mut active_face_ids, &mut needed_char_pairs);
    }
    for item in assets.displays.values() {
        if let ResolvedDisplayItem::String(segs) = item {
            collect_seg_chars(segs, &mut active_face_ids, &mut needed_char_pairs);
        }
    }

    // 收集视口原始缓冲文本内的非 ASCII 字符（按实际所属 Face 精确测宽）
    if viewport_has_non_ascii && start_b < end_b {
        let mut raw_bytes = Vec::with_capacity(end_b - start_b);
        snap.text.copy_byte_range(start_b, end_b, &mut raw_bytes);
        let mut distinct_non_ascii: FxHashSet<char> = FxHashSet::default();
        if let Ok(s) = std::str::from_utf8(&raw_bytes) {
            for ch in s.chars() {
                if ch as u32 >= 128 {
                    distinct_non_ascii.insert(ch);
                }
            }
        } else {
            let mut idx = 0usize;
            while idx < raw_bytes.len() {
                if let Some((code, clen)) = super::text_source::decode_one_char(
                    &raw_bytes,
                    idx,
                    super::text_source::TextEncoding::Multibyte,
                ) {
                    if code >= 128
                        && let Some(ch) = char::from_u32(code)
                    {
                        distinct_non_ascii.insert(ch);
                    }
                    idx += clen.max(1);
                } else {
                    break;
                }
            }
        }
        // 同时收集视口所有可能命中的非默认 Face（如 transient-heading / bold 等），一次性实测其宽
        let mut viewport_fids_for_non_ascii: Vec<FaceId> = Vec::with_capacity(active_face_ids.len() + 4);
        viewport_fids_for_non_ascii.push(FaceId::from(BasicFaceId::Default));
        for &fid in &active_face_ids {
            if fid != FaceId::from(BasicFaceId::Default)
                && !viewport_fids_for_non_ascii.contains(&fid)
            {
                viewport_fids_for_non_ascii.push(fid);
            }
        }
        // 也把视口里命名 face 顺手加入（防止命名 face 带不同字号/粗细）
        if has_face_prop && start_c < end_c {
            let mut c = start_c;
            while c < end_c {
                let (val_opt, _, run_end) =
                    buf.get_property_run_at_char_pos(CharPos0::new(c), sym_face);
                if let Some(v) = val_opt
                    && !v.is_nil()
                {
                    let bits = v.bits() as u64;
                    if let Some(st) = registry
                        .palette
                        .by_face_bits
                        .get(&bits)
                        .or_else(|| assets.extra_faces.get(&bits))
                    {
                        if !viewport_fids_for_non_ascii.contains(&st.face_id) {
                            viewport_fids_for_non_ascii.push(st.face_id);
                        }
                    }
                }
                let next_c = run_end.get();
                if next_c <= c {
                    break;
                }
                c = next_c;
            }
        }
        for &fid in &viewport_fids_for_non_ascii {
            for &ch in &distinct_non_ascii {
                needed_char_pairs.insert((fid, ch));
            }
        }
    }

    if newly_registered_faces {
        registry.flush_new_primary_fonts(font_metrics.as_deref_mut());
    }

    for &(fid, ch) in &needed_char_pairs {
        let adv = registry.measure_char_advance(fid, ch, font_metrics.as_deref_mut());
        assets.char_advances.insert((fid, ch), adv);
        if let Some(vert) = registry.measure_char_vertical(fid, ch, font_metrics.as_deref_mut()) {
            assets.char_verticals.insert((fid, ch), vert);
        }
    }
    for &fid in &active_face_ids {
        if let Some(tbl) = registry.face_ascii_advances.get(&fid) {
            assets.face_ascii_advances.insert(fid, *tbl);
        }
    }

    // 若最终确实没有任何富资产，回退 None 以免平白触发 Context 变动
    if assets.extra_faces.is_empty()
        && assets.displays.is_empty()
        && assets.point_affixes.is_empty()
        && !assets.has_invisibility_rules
        && assets.extra_byte_faces.is_empty()
        && assets.line_prefixes.is_empty()
        && assets.wrap_prefixes.is_empty()
        && assets.char_advances.is_empty()
        && assets.char_verticals.is_empty()
        && assets.face_ascii_advances.is_empty()
        && assets.line_numbers.is_none()
    {
        return None;
    }

    assets.semantic_hash = compute_assets_semantic_hash(&assets);
    Some(Arc::new(assets))
}

/// 将任意带文本属性的 Lisp 字符串（如 `before-string` / `after-string` / `mode-line` / `header-line` / `display` 字符串）
/// 展平为纯值 [`RichSegment`] 序列。
#[allow(clippy::too_many_arguments)]
pub(crate) fn flatten_lisp_string_to_segments(
    str_val: Value,
    env: &DisplayResolveEnv<'_>,
    registry: &mut FrameFaceRegistry,
    mut font_metrics: Option<&mut FontMetricsService>,
    base_face: &ResolvedFace,
    newly_registered: &mut bool,
    allow_replacing_display: bool,
    depth: u8,
) -> Vec<RichSegment> {
    let Some(text) = str_val.as_runtime_string_owned() else {
        return Vec::new();
    };
    if text.is_empty() {
        return Vec::new();
    }
    let Some(prop_table) = get_string_text_properties_table_for_value(str_val) else {
        return vec![RichSegment::Text {
            text: text.into_boxed_str(),
            style: None,
        }];
    };
    if prop_table.is_empty() {
        return vec![RichSegment::Text {
            text: text.into_boxed_str(),
            style: None,
        }];
    }

    let chars: Vec<char> = text.chars().collect();
    let total_chars = chars.len();
    let runs = prop_table.object_interval_runs_for_char_len(CharLen::new(total_chars));
    if runs.is_empty() {
        return vec![RichSegment::Text {
            text: text.into_boxed_str(),
            style: None,
        }];
    }

    let sym_face = Value::symbol("face");
    let sym_font_lock_face = Value::symbol("font-lock-face");
    let sym_display = Value::symbol("display");

    let mut out: Vec<RichSegment> = Vec::with_capacity(runs.len());
    let mut last_display_bits: Option<u64> = None;

    for run in runs {
        let c0 = run.start().get().min(total_chars);
        let c1 = run.end().get().min(total_chars);
        if c0 >= c1 {
            continue;
        }
        let run_face_val = prop_table
            .get_property_at_char_pos(CharPos0::new(c0), sym_face)
            .filter(|v| !v.is_nil())
            .or_else(|| {
                prop_table
                    .get_property_at_char_pos(CharPos0::new(c0), sym_font_lock_face)
                    .filter(|v| !v.is_nil())
            });
        let run_resolved_face = run_face_val
            .and_then(|fv| env.resolver.resolve_face_value_over(base_face, &fv));
        let mut run_style = run_face_val.and_then(|fv| {
            registry.resolve_or_register_face(
                fv,
                base_face,
                env.resolver,
                font_metrics.as_deref_mut(),
                newly_registered,
            )
        });
        let effective_face_for_display = run_resolved_face.as_ref().unwrap_or(base_face);

        let disp_val = prop_table
            .get_property_at_char_pos(CharPos0::new(c0), sym_display)
            .filter(|v| !v.is_nil());

        if let Some(dv) = disp_val {
            let dbits = dv.bits() as u64;
            if allow_replacing_display && depth < 4 {
                if let Some(resolved_item) = resolve_display_value(
                    dv,
                    DisplayPropertyObject::LispString,
                    env,
                    registry,
                    font_metrics.as_deref_mut(),
                    effective_face_for_display,
                    newly_registered,
                    depth,
                ) {
                    match resolved_item {
                        ResolvedDisplayItem::Modifiers {
                            raise_factor,
                            height_factor,
                            ..
                        } => {
                            last_display_bits = None;
                            let mut st = run_style.unwrap_or(registry.palette.default_style);
                            if let Some(hf) = height_factor {
                                let base_fs = if st.font_size > 0.0 {
                                    st.font_size
                                } else {
                                    registry.palette.font_size
                                };
                                st.font_size = (base_fs * hf).max(6.0);
                                st.line_height = (registry.palette.line_height * hf).max(1.0);
                                st.ascent = (registry.palette.ascent * hf).max(1.0);
                            }
                            if let Some(rf) = raise_factor {
                                st.raise_px += rf * registry.palette.line_height;
                            }
                            run_style = Some(st);
                        }
                        ResolvedDisplayItem::Image(img) => {
                            if last_display_bits != Some(dbits) {
                                last_display_bits = Some(dbits);
                                out.push(RichSegment::Image(img));
                            }
                            continue;
                        }
                        ResolvedDisplayItem::Space(spec) => {
                            if last_display_bits != Some(dbits) {
                                last_display_bits = Some(dbits);
                                out.push(RichSegment::Space {
                                    spec,
                                    style: run_style,
                                });
                            }
                            continue;
                        }
                        ResolvedDisplayItem::String(inner) => {
                            if last_display_bits != Some(dbits) {
                                last_display_bits = Some(dbits);
                                out.extend(inner.iter().cloned());
                            }
                            continue;
                        }
                        ResolvedDisplayItem::Fringe(mark) => {
                            if last_display_bits != Some(dbits) {
                                last_display_bits = Some(dbits);
                                out.push(RichSegment::Fringe(mark));
                            }
                            continue;
                        }
                        ResolvedDisplayItem::Empty => {
                            last_display_bits = Some(dbits);
                            continue;
                        }
                    }
                }
            }
        } else {
            last_display_bits = None;
        }

        let slice: String = chars[c0..c1].iter().collect();
        if !slice.is_empty() {
            out.push(RichSegment::Text {
                text: slice.into_boxed_str(),
                style: run_style,
            });
        }
    }

    out
}

/// 将 `line-prefix` / `wrap-prefix` 的 Lisp 值（字符串或 `(space ...)` 等 display spec）转为富片段。
fn prefix_value_to_segments(
    val: Value,
    env: &DisplayResolveEnv<'_>,
    registry: &mut FrameFaceRegistry,
    font_metrics: Option<&mut FontMetricsService>,
    base_face: &ResolvedFace,
    newly_registered: &mut bool,
) -> Vec<RichSegment> {
    if val.is_string() {
        return flatten_lisp_string_to_segments(
            val,
            env,
            registry,
            font_metrics,
            base_face,
            newly_registered,
            true,
            0,
        );
    }
    if let Some(item) = resolve_display_value(
        val,
        DisplayPropertyObject::LispString,
        env,
        registry,
        font_metrics,
        base_face,
        newly_registered,
        0,
    ) {
        return match item {
            ResolvedDisplayItem::Image(img) => vec![RichSegment::Image(img)],
            ResolvedDisplayItem::Space(spec) => vec![RichSegment::Space { spec, style: None }],
            ResolvedDisplayItem::String(segs) => segs.to_vec(),
            ResolvedDisplayItem::Fringe(mark) => vec![RichSegment::Fringe(mark)],
            ResolvedDisplayItem::Modifiers { .. } | ResolvedDisplayItem::Empty => Vec::new(),
        };
    }
    Vec::new()
}

/// 解析单个 GNU `'display` 属性值（图片、切片图片、`(space :align-to/:width/:height/:ascent)`、替换字符串、修饰符、fringe/margin）。
#[allow(clippy::too_many_arguments)]
pub(crate) fn resolve_display_value(
    val: Value,
    object: DisplayPropertyObject,
    env: &DisplayResolveEnv<'_>,
    registry: &mut FrameFaceRegistry,
    font_metrics: Option<&mut FontMetricsService>,
    face: &ResolvedFace,
    newly_registered: &mut bool,
    depth: u8,
) -> Option<ResolvedDisplayItem> {
    let when_lookup = match object {
        DisplayPropertyObject::Buffer => DisplayWhenLookup::Buffer { position: 1 },
        DisplayPropertyObject::LispString => DisplayWhenLookup::String {
            string: val,
            index: 0,
            anchor: None,
        },
    };
    let classified = classify_display_property_at(
        val,
        &DisplayWhenConditions::structural(),
        object,
        DisplayPropertyTarget::Graphical,
        when_lookup,
    );
    match classified.replacement() {
        Some(DisplayReplacementProperty::String) => {
            if depth >= 4 {
                return Some(ResolvedDisplayItem::Empty);
            }
            let segs = flatten_lisp_string_to_segments(
                classified.replacement_spec(),
                env,
                registry,
                font_metrics,
                face,
                newly_registered,
                false,
                depth + 1,
            );
            if segs.is_empty() {
                Some(ResolvedDisplayItem::Empty)
            } else {
                Some(ResolvedDisplayItem::String(Arc::from(segs)))
            }
        }
        Some(DisplayReplacementProperty::Stretch(parsed_space)) => {
            let spec = resolve_parsed_space(
                parsed_space,
                classified.replacement_spec(),
                env,
                registry,
                font_metrics,
                face,
            );
            Some(ResolvedDisplayItem::Space(spec))
        }
        Some(DisplayReplacementProperty::Media(DisplayMediaReplacementProperty::Image)) => {
            resolve_image_run_direct(
                &classified.replacement_spec(),
                classified.image_slice(),
                env,
                registry,
                font_metrics,
                face,
            )
        }
        Some(DisplayReplacementProperty::Media(_)) => Some(ResolvedDisplayItem::Empty),
        Some(DisplayReplacementProperty::Fringe(layout)) => {
            // 严格对齐 GNU `src/xdisp.c` (`handle_single_display_spec`) 与 `src/fringe.c`
            // (`draw_fringe_bitmap_1`)：从 `fringe-bitmap-registry` 解析位图索引，并依次在
            // `fringe` 基础 Face 上派生 `spec FACE` > `set-fringe-bitmap-face` > `fringe`。
            let Some((index, bitmap)) = env.evaluator.fringe_bitmap_for_symbol(layout.bitmap)
            else {
                return Some(ResolvedDisplayItem::Empty);
            };
            if index > u32::from(u16::MAX) {
                return Some(ResolvedDisplayItem::Empty);
            }
            let fringe_sym = Value::symbol("fringe");
            let fringe_base = env
                .resolver
                .resolve_face_from_value(&fringe_sym)
                .unwrap_or_else(|| registry.default_resolved.clone());
            let derived = layout
                .face
                .and_then(|fv| env.resolver.resolve_face_value_over(&fringe_base, &fv))
                .or_else(|| {
                    bitmap.face.as_deref().and_then(|name| {
                        let sym = Value::from_sym_id(intern(name));
                        env.resolver.resolve_face_value_over(&fringe_base, &sym)
                    })
                })
                .unwrap_or(fringe_base);
            let side = match layout.side {
                DisplayFringeSide::Left => FringeSide::Left,
                DisplayFringeSide::Right => FringeSide::Right,
            };
            Some(ResolvedDisplayItem::Fringe(ResolvedFringeMark {
                side,
                bitmap_index: index as u16,
                fg: FrameFaceRegistry::pixel_to_color(derived.fg),
                bg: FrameFaceRegistry::pixel_to_color(derived.bg),
            }))
        }
        Some(DisplayReplacementProperty::Margin(_)) => Some(ResolvedDisplayItem::Empty),
        None => {
            let m = classified.modifiers();
            if m.raise.is_some() || m.height.is_some() || m.space_width.is_some() {
                Some(ResolvedDisplayItem::Modifiers {
                    raise_factor: m.raise,
                    height_factor: m.height,
                    space_width_factor: m.space_width,
                })
            } else {
                None
            }
        }
    }
}

/// 用 GNU `calc_pixel_width_or_height` 精确解析 `(space :align-to/:width/:height/:ascent)` 规格。
fn resolve_parsed_space(
    parsed: &ParsedDisplaySpace,
    raw_spec: Value,
    env: &DisplayResolveEnv<'_>,
    registry: &mut FrameFaceRegistry,
    mut font_metrics: Option<&mut FontMetricsService>,
    face: &ResolvedFace,
) -> ResolvedSpaceSpec {
    let mut pctx = env.base_pctx.clone();
    // 补充当前 face 的字体宽高
    let face_cw = if face.font_size.is_finite() && face.font_size > 0.0 {
        if let Some(font_metrics) = font_metrics.as_deref_mut() {
            let fam = if face.font_family.is_empty() {
                "monospace"
            } else {
                face.font_family.as_ref()
            };
            let fm = font_metrics.font_metrics_for_selection(RealizedFaceFontSelection::new(
                fam,
                face.font_weight,
                face.font_slant.is_italic(),
                face.font_size,
            ));
            pctx.face_font_height = fm.line_height.max(1.0) as f64;
            fm.char_width.max(1.0) as f64
        } else {
            let scale = (face.font_size / env.default_font_size.max(1.0)).max(0.1);
            pctx.face_font_height = (env.default_line_h * scale).max(1.0) as f64;
            (env.default_char_w * scale).max(1.0) as f64
        }
    } else {
        env.default_char_w as f64
    };
    pctx.face_font_width = face_cw;

    // 收集表达式中引用的缓冲局部符号变量值（如 doom-modeline / org-mode 的动态对齐列）
    collect_lisp_symbol_values(&raw_spec, env.evaluator, env.buffer_id, &mut pctx.symbol_values, 0);

    // 若 `(space ...)` 内嵌 `(image ...)` 操作数，预解析图片尺寸
    if PixelCalcImageSizes::contains_image_operand(&raw_spec)
        && let Some(img_font) = registry.ensure_default_image_font(font_metrics.as_deref_mut())
    {
        let inputs = PixelCalcImageInputs {
            catalog: env.catalog.clone(),
            scale: env.image_scale_env,
            dimensions: DisplayImageDimensionEnvironment::new(
                env.default_font_size,
                env.default_line_h,
                env.default_char_w,
            ),
            default_fg: face.fg,
            default_bg: face.bg,
            frame_foreground: env.frame_fg,
            frame_background: env.frame_bg,
            platform_colors: Arc::clone(&env.platform_colors),
            pending_sync_images: None,
        };
        pctx.image_sizes = PixelCalcImageSizes::resolve_for_space_spec(&raw_spec, &inputs, &img_font);
    }

    let mut width_px = None;
    let mut align_to_px = None;
    let mut relative_width = None;
    let mut zero_width_ok = false;

    match &parsed.width {
        ParsedDisplaySpaceWidth::Length(DisplayLength::Pixels(px)) => {
            width_px = Some(px.max(0.0));
            zero_width_ok = true;
        }
        ParsedDisplaySpaceWidth::Length(DisplayLength::Em(n)) => {
            width_px = Some((*n * pctx.frame_column_width as f32).max(0.0));
            zero_width_ok = *n == 0.0;
        }
        ParsedDisplaySpaceWidth::Length(DisplayLength::Expr(expr)) => {
            if let Some(px) = calc_pixel_width_or_height(&pctx, expr, true, None) {
                width_px = Some((px as f32).max(0.0));
                zero_width_ok = true;
            }
        }
        ParsedDisplaySpaceWidth::RelativeToSource { factor } => {
            relative_width = Some(*factor);
            zero_width_ok = false;
        }
        ParsedDisplaySpaceWidth::AlignTo(expr) => {
            let mut align_to: i32 = -1;
            if let Some(px) = calc_pixel_width_or_height(&pctx, expr, true, Some(&mut align_to)) {
                let target_local_x = if align_to >= 0 {
                    (align_to as f32 + px as f32) - pctx.text_area_left as f32
                } else {
                    px as f32
                };
                align_to_px = Some(target_local_x.max(0.0));
                zero_width_ok = true;
            }
        }
    }

    let height_px = parsed.height.as_ref().and_then(|h| match h {
        DisplayLength::Pixels(px) => Some(px.trunc().max(0.0)),
        DisplayLength::Em(n) => Some((*n * pctx.frame_line_height as f32).trunc().max(0.0)),
        DisplayLength::Expr(expr) => {
            calc_pixel_width_or_height(&pctx, expr, false, None).map(|px| (px as f32).trunc().max(0.0))
        }
    });

    let ascent_px = match (&parsed.ascent, height_px) {
        (Some(DisplayLength::Pixels(px)), h_opt) => {
            let h = h_opt.unwrap_or(env.default_line_h);
            Some(px.trunc().clamp(0.0, h))
        }
        (Some(DisplayLength::Em(pct)), Some(h)) if *pct >= 0.0 && *pct <= 100.0 => {
            Some((h * pct / 100.0).trunc().clamp(0.0, h))
        }
        (Some(DisplayLength::Em(pct)), None) if *pct >= 0.0 && *pct <= 100.0 => {
            Some((env.default_line_h * pct / 100.0).trunc().clamp(0.0, env.default_line_h))
        }
        (Some(DisplayLength::Expr(expr)), h_opt) => {
            let h = h_opt.unwrap_or(env.default_line_h);
            calc_pixel_width_or_height(&pctx, expr, false, None)
                .map(|px| (px as f32).trunc().clamp(0.0, h))
        }
        (None, Some(h)) => {
            let ratio = env.default_ascent / env.default_line_h.max(1.0);
            Some((h * ratio).trunc().clamp(0.0, h))
        }
        _ => None,
    };

    ResolvedSpaceSpec {
        width_px,
        align_to_px,
        relative_width,
        height_px,
        ascent_px,
        zero_width_ok,
    }
}

/// 通过 `ImageCatalog` 直接非阻塞解析 `(image ...)` 及可选 `((slice X Y W H) (image ...))` 切片。
fn resolve_image_run_direct(
    display_prop: &Value,
    image_slice: Option<DisplayImageSliceSpec>,
    env: &DisplayResolveEnv<'_>,
    registry: &mut FrameFaceRegistry,
    mut font_metrics: Option<&mut FontMetricsService>,
    face: &ResolvedFace,
) -> Option<ResolvedDisplayItem> {
    let catalog = env.catalog.as_ref()?;
    let spec = parse_display_image_layout_with_colors(
        display_prop,
        face.fg,
        face.bg,
        env.frame_fg,
        env.frame_bg,
        &env.platform_colors,
    )?;
    let font = image_font_for_face(font_metrics.as_deref_mut(), face)
        .ok()
        .or_else(|| registry.ensure_default_image_font(font_metrics.as_deref_mut()))?;
    let ascent_policy = spec.ascent;
    let margin = spec.margin;
    let dims = DisplayImageDimensionEnvironment::new(
        if face.font_size.is_finite() && face.font_size > 0.0 {
            face.font_size
        } else {
            env.default_font_size
        },
        env.default_line_h,
        env.default_char_w,
    );
    let request = spec.into_resolve_request(env.image_scale_env, dims, font);
    let limit = env.image_scale_env.size_limit();
    let lookup = catalog.lookup(request, limit);

    let (
        image_id,
        full_w,
        full_h,
        eff_ascent,
        eff_margin,
        opaque_bg,
        presentation,
        truncate_ascent,
        animated,
    ) = match lookup {
        ImageLookup::Failed(failed) => {
            let Some(extent) = failed.failed_extent().drawable_extent() else {
                return Some(ResolvedDisplayItem::Empty);
            };
            (
                failed.placement().image_id(),
                extent.width() as f32,
                extent.height() as f32,
                DisplayImageAscentPolicy::default(),
                DisplayImageMargin::default(),
                None,
                ImageGlyphPresentation::FailedPlaceholder,
                true,
                false,
            )
        }
        other => {
            let placement = other.placement();
            let ready_meta = other.ready_metadata();
            let opaque_bg = ready_meta
                .and_then(|m| (!m.background_transparent).then_some(m.background));
            let animated = ready_meta
                .is_some_and(|m| m.embedded.frame_count().is_some_and(|c| c > 1));
            (
                placement.image_id(),
                placement.width().max(1) as f32,
                placement.height().max(1) as f32,
                ascent_policy,
                margin,
                opaque_bg,
                ImageGlyphPresentation::Texture,
                false,
                animated,
            )
        }
    };

    let (source_rect, width, height) = match image_slice {
        Some(slice) => {
            let Some(resolved) = slice.resolve(full_w, full_h) else {
                return Some(ResolvedDisplayItem::Empty);
            };
            (resolved.source_rect, resolved.width, resolved.height)
        }
        None => (ImageSourceRect::FULL, full_w, full_h),
    };
    let mut resolved_ascent =
        eff_ascent.resolve(height, env.default_line_h, env.default_ascent);
    if truncate_ascent {
        resolved_ascent = resolved_ascent.trunc();
    }

    Some(ResolvedDisplayItem::Image(ResolvedImageRun {
        image_id: ImageId::new(image_id.get()),
        source_rect,
        width: width.max(1.0),
        height: height.max(1.0),
        ascent: resolved_ascent,
        h_margin: eff_margin.horizontal,
        v_margin: eff_margin.vertical,
        fallback_bg: opaque_bg
            .map(Color::from_pixel)
            .unwrap_or(Color::TRANSPARENT),
        presentation,
        animated,
    }))
}

fn parse_overlay_priority(v: Value) -> (i64, i64) {
    if let Some(n) = v.as_fixnum() {
        return (n, 0);
    }
    if v.is_cons() {
        return (
            v.cons_car().as_fixnum().unwrap_or(0),
            v.cons_cdr().as_fixnum().unwrap_or(0),
        );
    }
    (0, 0)
}

fn overlay_category_prop(
    evaluator: &Context,
    buf: &neovm_core::buffer::Buffer,
    ov: Value,
    prop: Value,
    sym_category: Value,
) -> Option<Value> {
    let cat = buf.overlays().overlay_get_named(ov, sym_category)?;
    let sym_name = cat.as_bare_symbol_name()?;
    let sym_id = intern(sym_name);
    let plist = evaluator.obarray().symbol_plist_id(sym_id);
    if plist.is_nil() {
        return None;
    }
    plist_get(plist, &prop).filter(|v| !v.is_nil())
}

fn overlay_prop_with_category(
    evaluator: &Context,
    buf: &neovm_core::buffer::Buffer,
    ov: Value,
    prop: Value,
    sym_category: Value,
) -> Option<Value> {
    if let Some(v) = buf.overlays().overlay_get_named(ov, prop) {
        if !v.is_nil() {
            return Some(v);
        }
    }
    overlay_category_prop(evaluator, buf, ov, prop, sym_category)
}

fn collect_lisp_symbol_values(
    value: &Value,
    evaluator: &Context,
    buffer_id: BufferId,
    out: &mut HashMap<String, Value>,
    depth: u32,
) {
    if depth > 64 {
        return;
    }
    if let Some(name) = value.as_bare_symbol_name() {
        if !name.starts_with(':')
            && !matches!(
                name,
                "space"
                    | "image"
                    | "xwidget"
                    | "+"
                    | "-"
                    | "in"
                    | "mm"
                    | "cm"
                    | "height"
                    | "width"
                    | "text"
                    | "left"
                    | "right"
                    | "center"
                    | "left-fringe"
                    | "right-fringe"
                    | "left-margin"
                    | "right-margin"
                    | "scroll-bar"
                    | "nil"
                    | "t"
            )
            && !out.contains_key(name)
        {
            if let Some(v) = visible_display_value(evaluator, buffer_id, intern(name)) {
                out.insert(name.to_owned(), v);
            }
        }
        return;
    }
    if value.is_cons() {
        collect_lisp_symbol_values(&value.cons_car(), evaluator, buffer_id, out, depth + 1);
        collect_lisp_symbol_values(&value.cons_cdr(), evaluator, buffer_id, out, depth + 1);
    }
}

fn merge_invisible_ranges(mut ranges: Vec<InvisibleByteRange>) -> Vec<InvisibleByteRange> {
    ranges.retain(|r| r.start_byte < r.end_byte);
    if ranges.is_empty() {
        return ranges;
    }
    ranges.sort_by_key(|r| (r.start_byte, r.end_byte));
    let mut merged: Vec<InvisibleByteRange> = Vec::with_capacity(ranges.len());
    for r in ranges {
        if let Some(last) = merged.last_mut()
            && r.start_byte <= last.end_byte
        {
            last.end_byte = last.end_byte.max(r.end_byte);
            if last.ellipsis.is_none() && r.ellipsis.is_some() {
                last.ellipsis = r.ellipsis;
            }
            continue;
        }
        merged.push(r);
    }
    merged
}

#[inline]
fn decimal_digits(mut n: usize) -> usize {
    let mut d = 1usize;
    while n >= 10 {
        n /= 10;
        d += 1;
    }
    d
}

/// 对任意 Lisp `Value` 做有界结构哈希（防环、零堆分配），用于 `buffer-invisibility-spec` 与 `category` plist 变更检测。
fn hash_lisp_value_bounded(val: Value) -> u64 {
    fn rec(v: Value, depth: u8, budget: &mut usize, h: &mut FxHasher) {
        if *budget == 0 || depth > 16 {
            0xFFu8.hash(h);
            return;
        }
        *budget -= 1;
        if v.is_nil() {
            0u8.hash(h);
        } else if v.is_t() {
            1u8.hash(h);
        } else if let Some(n) = v.as_fixnum() {
            2u8.hash(h);
            n.hash(h);
        } else if let Some(f) = v.as_float() {
            3u8.hash(h);
            f.to_bits().hash(h);
        } else if let Some(name) = v.as_bare_symbol_name() {
            4u8.hash(h);
            name.hash(h);
        } else if let Some(s) = v.as_runtime_string_owned() {
            5u8.hash(h);
            s.hash(h);
        } else if v.is_cons() {
            6u8.hash(h);
            rec(v.cons_car(), depth + 1, budget, h);
            rec(v.cons_cdr(), depth + 1, budget, h);
        } else {
            7u8.hash(h);
            (v.bits() as u64).hash(h);
        }
    }
    let mut h = FxHasher::default();
    let mut budget = 128usize;
    rec(val, 0, &mut budget, &mut h);
    h.finish()
}

fn hash_style_entry(st: &BodyStyleEntry, h: &mut FxHasher) {
    st.face_id.get().hash(h);
    st.fg.r.to_bits().hash(h);
    st.fg.g.to_bits().hash(h);
    st.fg.b.to_bits().hash(h);
    st.fg.a.to_bits().hash(h);
    st.bg.r.to_bits().hash(h);
    st.bg.g.to_bits().hash(h);
    st.bg.b.to_bits().hash(h);
    st.bg.a.to_bits().hash(h);
    st.has_fg.hash(h);
    st.has_bg.hash(h);
    st.has_font.hash(h);
    st.bold.hash(h);
    st.italic.hash(h);
    st.underline.hash(h);
    st.underline_style.hash(h);
    if let Some(uc) = st.underline_color {
        1u8.hash(h);
        uc.r.to_bits().hash(h);
        uc.g.to_bits().hash(h);
        uc.b.to_bits().hash(h);
        uc.a.to_bits().hash(h);
    } else {
        0u8.hash(h);
    }
    st.strike_through.hash(h);
    st.overline.hash(h);
    st.extend.hash(h);
    if let Some(bc) = st.box_color {
        1u8.hash(h);
        bc.r.to_bits().hash(h);
        bc.g.to_bits().hash(h);
        bc.b.to_bits().hash(h);
        bc.a.to_bits().hash(h);
        st.box_width.to_bits().hash(h);
    } else {
        0u8.hash(h);
    }
    st.font_size.to_bits().hash(h);
    st.line_height.to_bits().hash(h);
    st.ascent.to_bits().hash(h);
    st.char_width.to_bits().hash(h);
    st.raise_px.to_bits().hash(h);
    st.space_width_factor.to_bits().hash(h);
}

#[inline]
pub(super) fn hash_body_style_entry(st: &BodyStyleEntry) -> u64 {
    let mut h = FxHasher::default();
    hash_style_entry(st, &mut h);
    h.finish()
}

fn hash_resolved_display_item_into(item: &ResolvedDisplayItem, h: &mut FxHasher) {
    match item {
        ResolvedDisplayItem::Image(img) => {
            1u8.hash(h);
            img.image_id.get().hash(h);
            img.width.to_bits().hash(h);
            img.height.to_bits().hash(h);
            img.ascent.to_bits().hash(h);
            img.h_margin.to_bits().hash(h);
            img.v_margin.to_bits().hash(h);
            img.source_rect.x().to_bits().hash(h);
            img.source_rect.y().to_bits().hash(h);
            img.source_rect.width().to_bits().hash(h);
            img.source_rect.height().to_bits().hash(h);
            img.fallback_bg.r.to_bits().hash(h);
            img.fallback_bg.g.to_bits().hash(h);
            img.fallback_bg.b.to_bits().hash(h);
            img.fallback_bg.a.to_bits().hash(h);
            (img.presentation as u8).hash(h);
            img.animated.hash(h);
        }
        ResolvedDisplayItem::Space(spec) => {
            2u8.hash(h);
            spec.width_px.map(f32::to_bits).hash(h);
            spec.align_to_px.map(f32::to_bits).hash(h);
            spec.relative_width.map(f32::to_bits).hash(h);
            spec.height_px.map(f32::to_bits).hash(h);
            spec.ascent_px.map(f32::to_bits).hash(h);
            spec.zero_width_ok.hash(h);
        }
        ResolvedDisplayItem::String(segs) => {
            3u8.hash(h);
            hash_rich_segments(segs, h);
        }
        ResolvedDisplayItem::Fringe(mark) => {
            6u8.hash(h);
            (mark.side as u8).hash(h);
            mark.bitmap_index.hash(h);
            mark.fg.r.to_bits().hash(h);
            mark.fg.g.to_bits().hash(h);
            mark.fg.b.to_bits().hash(h);
            mark.fg.a.to_bits().hash(h);
            mark.bg.r.to_bits().hash(h);
            mark.bg.g.to_bits().hash(h);
            mark.bg.b.to_bits().hash(h);
            mark.bg.a.to_bits().hash(h);
        }
        ResolvedDisplayItem::Modifiers {
            raise_factor,
            height_factor,
            space_width_factor,
        } => {
            4u8.hash(h);
            raise_factor.map(f32::to_bits).hash(h);
            height_factor.map(f32::to_bits).hash(h);
            space_width_factor.map(f32::to_bits).hash(h);
        }
        ResolvedDisplayItem::Empty => 5u8.hash(h),
    }
}

#[inline]
pub(super) fn hash_resolved_display_item(item: &ResolvedDisplayItem) -> u64 {
    let mut h = FxHasher::default();
    hash_resolved_display_item_into(item, &mut h);
    h.finish()
}

fn hash_rich_segments(segs: &[RichSegment], h: &mut FxHasher) {
    segs.len().hash(h);
    for seg in segs {
        match seg {
            RichSegment::Text { text, style } => {
                1u8.hash(h);
                text.hash(h);
                if let Some(st) = style {
                    hash_style_entry(st, h);
                }
            }
            RichSegment::Image(img) => {
                2u8.hash(h);
                img.image_id.get().hash(h);
                img.width.to_bits().hash(h);
                img.height.to_bits().hash(h);
                img.ascent.to_bits().hash(h);
                img.source_rect.x().to_bits().hash(h);
                img.source_rect.y().to_bits().hash(h);
                img.source_rect.width().to_bits().hash(h);
                img.source_rect.height().to_bits().hash(h);
                (img.presentation as u8).hash(h);
                img.animated.hash(h);
            }
            RichSegment::Space { spec, style } => {
                3u8.hash(h);
                spec.width_px.map(f32::to_bits).hash(h);
                spec.align_to_px.map(f32::to_bits).hash(h);
                spec.relative_width.map(f32::to_bits).hash(h);
                spec.height_px.map(f32::to_bits).hash(h);
                spec.ascent_px.map(f32::to_bits).hash(h);
                spec.zero_width_ok.hash(h);
                if let Some(st) = style {
                    hash_style_entry(st, h);
                }
            }
            RichSegment::Fringe(mark) => {
                4u8.hash(h);
                (mark.side as u8).hash(h);
                mark.bitmap_index.hash(h);
                mark.fg.r.to_bits().hash(h);
                mark.fg.g.to_bits().hash(h);
                mark.fg.b.to_bits().hash(h);
                mark.fg.a.to_bits().hash(h);
                mark.bg.r.to_bits().hash(h);
                mark.bg.g.to_bits().hash(h);
                mark.bg.b.to_bits().hash(h);
                mark.bg.a.to_bits().hash(h);
            }
        }
    }
}

pub(super) fn compute_assets_semantic_hash(assets: &WindowRenderAssets) -> u64 {
    let mut h = FxHasher::default();
    assets.invisibility_spec_hash.hash(&mut h);
    assets.display_value_epoch.hash(&mut h);
    let mut cat_keys: Vec<u64> = assets.category_plists.keys().copied().collect();
    cat_keys.sort_unstable();
    for k in cat_keys {
        k.hash(&mut h);
        assets.category_plists[&k].hash(&mut h);
    }

    let mut extra_face_keys: Vec<u64> = assets.extra_faces.keys().copied().collect();
    extra_face_keys.sort_unstable();
    for k in extra_face_keys {
        k.hash(&mut h);
        hash_style_entry(&assets.extra_faces[&k], &mut h);
    }

    let mut disp_keys: Vec<u64> = assets.displays.keys().copied().collect();
    disp_keys.sort_unstable();
    for k in disp_keys {
        k.hash(&mut h);
        hash_resolved_display_item_into(&assets.displays[&k], &mut h);
    }

    for aff in &assets.point_affixes {
        aff.byte_pos.hash(&mut h);
        aff.phase.hash(&mut h);
        hash_rich_segments(&aff.segments, &mut h);
    }
    assets.has_invisibility_rules.hash(&mut h);
    for inv in &assets.invisible_ranges {
        inv.start_byte.hash(&mut h);
        inv.end_byte.hash(&mut h);
        inv.ellipsis.hash(&mut h);
    }
    for r in &assets.extra_byte_faces {
        r.start_byte.hash(&mut h);
        r.end_byte.hash(&mut h);
        r.is_overlay.hash(&mut h);
        r.priority.hash(&mut h);
        r.order.hash(&mut h);
        hash_style_entry(&r.style, &mut h);
    }
    for r in &assets.line_prefixes {
        r.start_byte.hash(&mut h);
        r.end_byte.hash(&mut h);
        r.is_overlay.hash(&mut h);
        r.priority.hash(&mut h);
        r.order.hash(&mut h);
        hash_rich_segments(&r.segments, &mut h);
    }
    for r in &assets.wrap_prefixes {
        r.start_byte.hash(&mut h);
        r.end_byte.hash(&mut h);
        r.is_overlay.hash(&mut h);
        r.priority.hash(&mut h);
        r.order.hash(&mut h);
        hash_rich_segments(&r.segments, &mut h);
    }
    let mut adv_keys: Vec<(FaceId, char)> = assets.char_advances.keys().copied().collect();
    adv_keys.sort_unstable_by_key(|&(fid, ch)| (fid.get(), ch as u32));
    for k in adv_keys {
        k.0.get().hash(&mut h);
        (k.1 as u32).hash(&mut h);
        assets.char_advances[&k].to_bits().hash(&mut h);
    }
    let mut vert_keys: Vec<(FaceId, char)> = assets.char_verticals.keys().copied().collect();
    vert_keys.sort_unstable_by_key(|&(fid, ch)| (fid.get(), ch as u32));
    for k in vert_keys {
        k.0.get().hash(&mut h);
        (k.1 as u32).hash(&mut h);
        let (a, d) = assets.char_verticals[&k];
        a.to_bits().hash(&mut h);
        d.to_bits().hash(&mut h);
    }
    if let Some(lnum) = assets.line_numbers {
        lnum.mode.hash(&mut h);
        lnum.width_px.to_bits().hash(&mut h);
        lnum.current_line.hash(&mut h);
        lnum.total_lines.hash(&mut h);
        hash_style_entry(&lnum.normal_style, &mut h);
        hash_style_entry(&lnum.current_style, &mut h);
    }
    h.finish()
}
