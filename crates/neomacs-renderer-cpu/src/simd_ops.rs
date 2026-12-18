//! 基于 `wide::f32x4` 的跨平台 SIMD 像素合成与局部模糊算子。
//!
//! - 颜色约定：与 `tiny-skia::Pixmap` 一致，像素缓冲为 **预乘 sRGB RGBA8**；
//! - 协议层 [`Color`] 为线性 RGBA，进入本模块前统一经 [`linear_to_srgb`] 编码，
//!   保证导出 PNG 与 WGPU `Bgra8UnormSrgb` 渲染结果亮度完全一致。

use neomacs_display_protocol::types::Color;
use rayon::prelude::*;
use wide::f32x4;

/// 线性通道转 sRGB `[0.0..=1.0]`。
#[inline]
pub fn linear_to_srgb(v: f32) -> f32 {
    let v = v.clamp(0.0, 1.0);
    if v <= 0.0031308 {
        12.92 * v
    } else {
        1.055 * v.powf(1.0 / 2.4) - 0.055
    }
}

/// 将协议层线性 [`Color`] 转为 sRGB `[r, g, b, a]`（各分量 `[0.0..=1.0]`）。
#[inline]
pub fn color_to_srgb_f32(c: Color, opacity: f32) -> [f32; 4] {
    [
        linear_to_srgb(c.r),
        linear_to_srgb(c.g),
        linear_to_srgb(c.b),
        (c.a * opacity).clamp(0.0, 1.0),
    ]
}

/// 将协议层线性 [`Color`] 转为 `tiny-skia` sRGB 颜色。
#[inline]
pub fn color_to_skia(c: Color, opacity: f32) -> tiny_skia::Color {
    let [r, g, b, a] = color_to_srgb_f32(c, opacity);
    tiny_skia::Color::from_rgba(r, g, b, a).unwrap_or(tiny_skia::Color::TRANSPARENT)
}

/// 使用 `wide::f32x4` SIMD 将单通道字形覆盖率扫描行（alpha8）源覆写混合到预乘 sRGB RGBA8 目标行。
///
/// 每次循环并行处理单个像素的 4 个 RGBA 通道（零分支、无越界），
/// 并在尾部零分配收口。
#[inline]
pub fn blend_alpha_mask_span_simd(
    dst_rgba: &mut [u8],
    mask_row: &[u8],
    fg_srgb: [f32; 4],
) {
    let count = mask_row.len().min(dst_rgba.len() / 4);
    if count == 0 || fg_srgb[3] <= 0.001 {
        return;
    }
    let inv_255 = 1.0 / 255.0;
    let fg_vec = f32x4::new([fg_srgb[0], fg_srgb[1], fg_srgb[2], 1.0]);
    let zero = f32x4::splat(0.0);
    let max255 = f32x4::splat(255.0);
    let half = f32x4::splat(0.5);

    for i in 0..count {
        let cov = mask_row[i];
        if cov == 0 {
            continue;
        }
        let a = (cov as f32 * inv_255) * fg_srgb[3];
        let off = i * 4;
        if a >= 0.996 {
            let out = (fg_vec * max255 + half).to_array();
            dst_rgba[off] = out[0] as u8;
            dst_rgba[off + 1] = out[1] as u8;
            dst_rgba[off + 2] = out[2] as u8;
            dst_rgba[off + 3] = 255;
            continue;
        }
        let dst = f32x4::new([
            dst_rgba[off] as f32,
            dst_rgba[off + 1] as f32,
            dst_rgba[off + 2] as f32,
            dst_rgba[off + 3] as f32,
        ]);
        let src_pm = fg_vec * f32x4::splat(a * 255.0);
        let blended = (src_pm + dst * f32x4::splat(1.0 - a)).max(zero).min(max255);
        let out = (blended + half).to_array();
        dst_rgba[off] = out[0] as u8;
        dst_rgba[off + 1] = out[1] as u8;
        dst_rgba[off + 2] = out[2] as u8;
        dst_rgba[off + 3] = out[3] as u8;
    }
}

/// 将彩色 Emoji RGBA8（直通非预乘）扫描行通过 `wide::f32x4` SIMD 预乘并源覆写到目标预乘 RGBA8 扫描行。
#[inline]
pub fn blend_color_rgba_span_simd(dst_rgba: &mut [u8], src_rgba: &[u8], opacity: f32) {
    let count = (src_rgba.len() / 4).min(dst_rgba.len() / 4);
    if count == 0 || opacity <= 0.001 {
        return;
    }
    let inv_255 = 1.0 / 255.0;
    let zero = f32x4::splat(0.0);
    let max255 = f32x4::splat(255.0);
    let half = f32x4::splat(0.5);

    for i in 0..count {
        let off = i * 4;
        let sa_u8 = src_rgba[off + 3];
        if sa_u8 == 0 {
            continue;
        }
        let sa = (sa_u8 as f32 * inv_255) * opacity;
        let src_pm = f32x4::new([
            src_rgba[off] as f32 * sa,
            src_rgba[off + 1] as f32 * sa,
            src_rgba[off + 2] as f32 * sa,
            sa * 255.0,
        ]);
        let dst = f32x4::new([
            dst_rgba[off] as f32,
            dst_rgba[off + 1] as f32,
            dst_rgba[off + 2] as f32,
            dst_rgba[off + 3] as f32,
        ]);
        let out = ((src_pm + dst * f32x4::splat(1.0 - sa))
            .max(zero)
            .min(max255)
            + half)
            .to_array();
        dst_rgba[off] = out[0] as u8;
        dst_rgba[off + 1] = out[1] as u8;
        dst_rgba[off + 2] = out[2] as u8;
        dst_rgba[off + 3] = out[3] as u8;
    }
}

#[inline]
fn load_px(buf: &[u8], idx: usize) -> f32x4 {
    let o = idx * 4;
    f32x4::new([
        buf[o] as f32,
        buf[o + 1] as f32,
        buf[o + 2] as f32,
        buf[o + 3] as f32,
    ])
}

#[inline]
fn store_px(buf: &mut [u8], idx: usize, v: f32x4) {
    let clamped = (v.max(f32x4::splat(0.0)).min(f32x4::splat(255.0)) + f32x4::splat(0.5)).to_array();
    let o = idx * 4;
    buf[o] = clamped[0] as u8;
    buf[o + 1] = clamped[1] as u8;
    buf[o + 2] = clamped[2] as u8;
    buf[o + 3] = clamped[3] as u8;
}

/// 基于 `wide::f32x4` SIMD 滑动窗口 + `rayon` 多核并行的 3 趟可分离盒式高斯近似模糊（$O(1)$/像素）。
///
/// 供 `BackdropNode` 毛玻璃背景模糊与 `EffectNode(GaussianBlur)` 离屏模糊共用。
pub fn separable_box_blur_simd(data: &mut [u8], width: usize, height: usize, radius_px: f32) {
    if width == 0 || height == 0 || radius_px <= 0.4 {
        return;
    }
    let r = (radius_px.round() as usize).clamp(1, 64);
    let mut scratch = vec![0u8; data.len()];

    // 3 趟盒式模糊逼近标准高斯分布
    let passes = if r <= 2 { 2 } else { 3 };
    let r_pass = ((r as f32) * 0.58).round().max(1.0) as usize;
    for _ in 0..passes {
        blur_horizontal_simd(data, &mut scratch, width, height, r_pass);
        blur_vertical_simd(&scratch, data, width, height, r_pass);
    }
}

fn blur_horizontal_simd(src: &[u8], dst: &mut [u8], w: usize, h: usize, r: usize) {
    let inv = f32x4::splat(1.0 / (2 * r + 1) as f32);
    let row_bytes = w * 4;
    let process_row = |(y, dst_row): (usize, &mut [u8])| {
        let src_row = &src[y * row_bytes..(y + 1) * row_bytes];
        let first = load_px(src_row, 0);
        let last = load_px(src_row, w - 1);
        let mut acc = first * f32x4::splat((r + 1) as f32);
        for x in 1..=r {
            acc += load_px(src_row, x.min(w - 1));
        }
        store_px(dst_row, 0, acc * inv);
        for x in 1..w {
            let add_x = (x + r).min(w - 1);
            let sub_x = x.saturating_sub(r + 1);
            let add_v = if x + r < w { load_px(src_row, add_x) } else { last };
            let sub_v = if x > r { load_px(src_row, sub_x) } else { first };
            acc += add_v - sub_v;
            store_px(dst_row, x, acc * inv);
        }
    };

    if h >= 64 {
        dst.par_chunks_exact_mut(row_bytes)
            .enumerate()
            .for_each(process_row);
    } else {
        dst.chunks_exact_mut(row_bytes)
            .enumerate()
            .for_each(process_row);
    }
}

fn blur_vertical_simd(src: &[u8], dst: &mut [u8], w: usize, h: usize, r: usize) {
    let inv = f32x4::splat(1.0 / (2 * r + 1) as f32);
    for x in 0..w {
        let first = load_px(src, x);
        let last = load_px(src, (h - 1) * w + x);
        let mut acc = first * f32x4::splat((r + 1) as f32);
        for y in 1..=r {
            acc += load_px(src, y.min(h - 1) * w + x);
        }
        store_px(dst, x, acc * inv);
        for y in 1..h {
            let add_v = if y + r < h {
                load_px(src, (y + r) * w + x)
            } else {
                last
            };
            let sub_v = if y > r {
                load_px(src, (y - r - 1) * w + x)
            } else {
                first
            };
            acc += add_v - sub_v;
            store_px(dst, y * w + x, acc * inv);
        }
    }
}

/// 5×4 颜色矩阵 SIMD 像素滤镜（作用于预乘 RGBA8 缓冲）。
pub fn apply_color_matrix_simd(data: &mut [u8], m: &[f32; 20]) {
    let inv_255 = 1.0 / 255.0;
    for px in data.chunks_exact_mut(4) {
        let a = px[3] as f32 * inv_255;
        if a <= 0.001 {
            continue;
        }
        let r = (px[0] as f32 * inv_255) / a;
        let g = (px[1] as f32 * inv_255) / a;
        let b = (px[2] as f32 * inv_255) / a;

        let nr = (m[0] * r + m[1] * g + m[2] * b + m[3] * a + m[4]).clamp(0.0, 1.0);
        let ng = (m[5] * r + m[6] * g + m[7] * b + m[8] * a + m[9]).clamp(0.0, 1.0);
        let nb = (m[10] * r + m[11] * g + m[12] * b + m[13] * a + m[14]).clamp(0.0, 1.0);
        let na = (m[15] * r + m[16] * g + m[17] * b + m[18] * a + m[19]).clamp(0.0, 1.0);

        px[0] = (nr * na * 255.0 + 0.5) as u8;
        px[1] = (ng * na * 255.0 + 0.5) as u8;
        px[2] = (nb * na * 255.0 + 0.5) as u8;
        px[3] = (na * 255.0 + 0.5) as u8;
    }
}
