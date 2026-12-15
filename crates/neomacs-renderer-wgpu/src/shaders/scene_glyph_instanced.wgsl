// Scene IR 统一 Instanced 字形着色器（Alpha / ClearType Subpixel / Transparent / Color Sprite）。
// 1 字 = 1 个 GlyphInstance（80 字节），由 Vertex Shader 自动生成 6 顶点，
// 相比 CPU 展开 6 顶点方案减少 ~6x CPU 组装与 PCIe 顶点上传带宽，
// 并 100% 保留与 glyph_coverage.wgsl 相同的 DirectWrite gamma-1.4 / ClearType 混合数学。

struct Uniforms {
    screen_size: vec2<f32>,
    time: f32,
    content_alpha: f32,
    content_scale: f32,
    _pivot_padding: f32,
    content_pivot: vec2<f32>,
}

@group(0) @binding(0)
var<uniform> uniforms: Uniforms;

@group(1) @binding(0)
var glyph_texture: texture_2d<f32>;
@group(1) @binding(1)
var glyph_sampler: sampler;

struct GlyphInstanceInput {
    // [x, y, w, h] 逻辑屏幕坐标
    @location(0) dst_rect: vec4<f32>,
    // [u_min, v_min, u_max, v_max]
    @location(1) atlas_uv: vec4<f32>,
    @location(2) fg_color: vec4<f32>,
    @location(3) bg_color: vec4<f32>,
    // [mode (0=Standard, 1=DirectWrite), enhanced_contrast, contrast_boost, clear_type_level]
    @location(4) blend_params: vec4<f32>,
}

struct VertexOutput {
    @builtin(position) clip_position: vec4<f32>,
    @location(0) tex_coords: vec2<f32>,
    @location(1) @interpolate(flat) fg_color: vec4<f32>,
    @location(2) @interpolate(flat) bg_color: vec4<f32>,
    @location(3) @interpolate(flat) blend_params: vec4<f32>,
}

fn scale_position(p: vec2<f32>) -> vec2<f32> {
    return vec2<f32>(
        uniforms.content_pivot.x + (p.x - uniforms.content_pivot.x) * uniforms.content_scale,
        uniforms.content_pivot.y + (p.y - uniforms.content_pivot.y) * uniforms.content_scale,
    );
}

@vertex
fn vs_main(
    @builtin(vertex_index) vid: u32,
    inst: GlyphInstanceInput,
) -> VertexOutput {
    var corner = vec2<f32>(0.0, 0.0);
    switch vid {
        case 0u: { corner = vec2<f32>(0.0, 0.0); }
        case 1u: { corner = vec2<f32>(1.0, 0.0); }
        case 2u: { corner = vec2<f32>(1.0, 1.0); }
        case 3u: { corner = vec2<f32>(0.0, 0.0); }
        case 4u: { corner = vec2<f32>(1.0, 1.0); }
        default: { corner = vec2<f32>(0.0, 1.0); }
    }

    let pos = inst.dst_rect.xy + corner * inst.dst_rect.zw;
    let scaled = scale_position(pos);
    let x = (scaled.x / uniforms.screen_size.x) * 2.0 - 1.0;
    let y = 1.0 - (scaled.y / uniforms.screen_size.y) * 2.0;

    let uv = mix(inst.atlas_uv.xy, inst.atlas_uv.zw, corner);

    var out: VertexOutput;
    out.clip_position = vec4<f32>(x, y, 0.0, 1.0);
    out.tex_coords = uv;
    out.fg_color = inst.fg_color;
    out.bg_color = inst.bg_color;
    out.blend_params = inst.blend_params;
    return out;
}

fn linear_to_srgb(rgb: vec3<f32>) -> vec3<f32> {
    return select(
        1.055 * pow(max(rgb, vec3(0.0)), vec3(1.0 / 2.4)) - 0.055,
        12.92 * rgb,
        rgb <= vec3(0.0031308),
    );
}

fn srgb_to_linear(rgb: vec3<f32>) -> vec3<f32> {
    return select(
        pow((rgb + 0.055) / 1.055, vec3(2.4)),
        rgb / 12.92,
        rgb <= vec3(0.04045),
    );
}

const DWRITE_GAMMA_1_4_RATIOS: vec4<f32> = vec4<f32>(
    0.07448074,
    -0.39785412,
    0.82311803,
    -0.22959686,
);

fn dwrite_light_on_dark_contrast(base_contrast: f32, fg_srgb: vec3<f32>) -> f32 {
    return base_contrast * clamp(dot(fg_srgb, vec3<f32>(0.30, 0.59, 0.11) * -4.0) + 3.0, 0.0, 1.0);
}

fn dwrite_calc_color_intensity(fg_srgb: vec3<f32>) -> f32 {
    return dot(fg_srgb, vec3<f32>(0.25, 0.5, 0.25));
}

fn dwrite_enhance_contrast(alpha: f32, k: f32) -> f32 {
    return alpha * (k + 1.0) / (alpha * k + 1.0);
}

fn dwrite_enhance_contrast3(alpha: vec3<f32>, k: f32) -> vec3<f32> {
    return alpha * (k + 1.0) / (alpha * k + 1.0);
}

fn dwrite_apply_alpha_correction(a: f32, f: f32, g: vec4<f32>) -> f32 {
    return a + a * (1.0 - a) * ((g.x * f + g.y) * a + (g.z * f + g.w));
}

fn dwrite_apply_alpha_correction3(a: vec3<f32>, f: vec3<f32>, g: vec4<f32>) -> vec3<f32> {
    return a + a * (1.0 - a) * ((g.x * f + g.y) * a + (g.z * f + g.w));
}

fn dwrite_grayscale_alpha(raw_coverage: f32, fg_srgb: vec3<f32>, blend_params: vec4<f32>) -> f32 {
    let k = blend_params.z + dwrite_light_on_dark_contrast(blend_params.y, fg_srgb);
    let intensity = dwrite_calc_color_intensity(fg_srgb);
    let contrasted = dwrite_enhance_contrast(raw_coverage, k);
    return clamp(
        dwrite_apply_alpha_correction(contrasted, intensity, DWRITE_GAMMA_1_4_RATIOS),
        0.0,
        1.0,
    );
}

@fragment
fn fs_subpixel(in: VertexOutput) -> @location(0) vec4<f32> {
    let coverage = textureSample(glyph_texture, glyph_sampler, in.tex_coords).rgb;
    if max(coverage.r, max(coverage.g, coverage.b)) <= 0.0 {
        discard;
    }
    let fg_srgb = linear_to_srgb(in.fg_color.rgb);
    let bg_srgb = linear_to_srgb(in.bg_color.rgb);
    var effective = coverage;
    if in.blend_params.x > 0.5 {
        let level = clamp(in.blend_params.w, 0.0, 1.0);
        if level < 1.0 {
            let gray = vec3<f32>((coverage.r + coverage.g + coverage.b) / 3.0);
            effective = mix(gray, coverage, level);
        }
        let k = in.blend_params.z + dwrite_light_on_dark_contrast(in.blend_params.y, fg_srgb);
        let contrasted = dwrite_enhance_contrast3(effective, k);
        effective = clamp(
            dwrite_apply_alpha_correction3(contrasted, fg_srgb, DWRITE_GAMMA_1_4_RATIOS),
            vec3<f32>(0.0),
            vec3<f32>(1.0),
        );
    }
    let rgb = mix(bg_srgb, fg_srgb, effective * in.fg_color.a);
    return vec4<f32>(srgb_to_linear(rgb), uniforms.content_alpha);
}

@fragment
fn fs_grayscale(in: VertexOutput) -> @location(0) vec4<f32> {
    let coverage = textureSample(glyph_texture, glyph_sampler, in.tex_coords).r;
    if coverage <= 0.0 {
        discard;
    }
    let fg_srgb = linear_to_srgb(in.fg_color.rgb);
    let bg_srgb = linear_to_srgb(in.bg_color.rgb);
    var effective = coverage;
    if in.blend_params.x > 0.5 {
        effective = dwrite_grayscale_alpha(coverage, fg_srgb, in.blend_params);
    }
    let rgb = mix(bg_srgb, fg_srgb, vec3<f32>(effective * in.fg_color.a));
    return vec4<f32>(srgb_to_linear(rgb), uniforms.content_alpha);
}

@fragment
fn fs_transparent(in: VertexOutput) -> @location(0) vec4<f32> {
    let raw_coverage = textureSample(glyph_texture, glyph_sampler, in.tex_coords).r;
    var effective = raw_coverage;
    if in.blend_params.x > 0.5 && raw_coverage > 0.0 {
        effective = dwrite_grayscale_alpha(raw_coverage, linear_to_srgb(in.fg_color.rgb), in.blend_params);
    }
    return vec4<f32>(in.fg_color.rgb, effective * in.fg_color.a * uniforms.content_alpha);
}

@fragment
fn fs_color(in: VertexOutput) -> @location(0) vec4<f32> {
    let texel = textureSample(glyph_texture, glyph_sampler, in.tex_coords);
    return vec4<f32>(texel.rgb * in.fg_color.rgb, texel.a * in.fg_color.a * uniforms.content_alpha);
}
