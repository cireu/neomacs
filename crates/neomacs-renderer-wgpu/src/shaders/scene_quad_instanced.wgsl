// Scene IR 统一 Instanced SDF 矩形着色器。
// 单次 Instanced Draw(0..6, instance_range) 即可绘制：
// - kind=0: 实心矩形（背景、选区、下划线、删除线、光标）
// - kind=1: 圆角填充/边框矩形（Box face、圆角滚动条、Child-frame 边框）
// - kind=2: 波浪下划线（Wave underline，片元级抗锯齿正弦波，无需 CPU 拆几十个 1px 矩形！）
// - kind=3: 纵向线性渐变矩形（fill_color -> border_color，承载 bg_gradient 零回退）
// - kind=4: SDF 柔和外阴影（ChildFrame / PopupMenu / Tooltip 零离屏投影）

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

struct QuadInstanceInput {
    // [x, y, w, h]
    @location(0) bounds: vec4<f32>,
    // 填充色（linear RGBA）
    @location(1) fill_color: vec4<f32>,
    // 边框色（linear RGBA）
    @location(2) border_color: vec4<f32>,
    // [top, right, bottom, left] 边框宽度
    @location(3) border_widths: vec4<f32>,
    // [tl, tr, br, bl] 圆角半径
    @location(4) corner_radii: vec4<f32>,
    // [kind (0=solid, 1=rounded_box, 2=wave), wave_amp, wave_wavelength, extra]
    @location(5) kind_params: vec4<f32>,
}

struct VertexOutput {
    @builtin(position) clip_position: vec4<f32>,
    @location(0) local_pos: vec2<f32>,
    @location(1) @interpolate(flat) rect_size: vec2<f32>,
    @location(2) @interpolate(flat) fill_color: vec4<f32>,
    @location(3) @interpolate(flat) border_color: vec4<f32>,
    @location(4) @interpolate(flat) border_widths: vec4<f32>,
    @location(5) @interpolate(flat) corner_radii: vec4<f32>,
    @location(6) @interpolate(flat) kind_params: vec4<f32>,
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
    inst: QuadInstanceInput,
) -> VertexOutput {
    // 6 顶点生成 2 个三角形构成一个 Quad
    var corner = vec2<f32>(0.0, 0.0);
    switch vid {
        case 0u: { corner = vec2<f32>(0.0, 0.0); }
        case 1u: { corner = vec2<f32>(1.0, 0.0); }
        case 2u: { corner = vec2<f32>(1.0, 1.0); }
        case 3u: { corner = vec2<f32>(0.0, 0.0); }
        case 4u: { corner = vec2<f32>(1.0, 1.0); }
        default: { corner = vec2<f32>(0.0, 1.0); }
    }

    let local = corner * inst.bounds.zw;
    let world = inst.bounds.xy + local;
    let scaled = scale_position(world);
    let x = (scaled.x / uniforms.screen_size.x) * 2.0 - 1.0;
    let y = 1.0 - (scaled.y / uniforms.screen_size.y) * 2.0;

    var out: VertexOutput;
    out.clip_position = vec4<f32>(x, y, 0.0, 1.0);
    out.local_pos = local;
    out.rect_size = inst.bounds.zw;
    out.fill_color = inst.fill_color;
    out.border_color = inst.border_color;
    out.border_widths = inst.border_widths;
    out.corner_radii = inst.corner_radii;
    out.kind_params = inst.kind_params;
    return out;
}

fn sd_rounded_box(p: vec2<f32>, half_size: vec2<f32>, radii: vec4<f32>) -> f32 {
    // radii: x=tl, y=tr, z=br, w=bl
    let r_right = select(radii.z, radii.y, p.y < 0.0);
    let r_left = select(radii.w, radii.x, p.y < 0.0);
    let r = select(r_left, r_right, p.x > 0.0);
    let q = abs(p) - half_size + vec2<f32>(r, r);
    return min(max(q.x, q.y), 0.0) + length(max(q, vec2<f32>(0.0, 0.0))) - r;
}

@fragment
fn fs_main(in: VertexOutput) -> @location(0) vec4<f32> {
    let kind = in.kind_params.x;
    if kind < 0.5 {
        // 实心矩形快路径
        return vec4<f32>(in.fill_color.rgb, in.fill_color.a * uniforms.content_alpha);
    }

    if kind > 3.5 {
        // kind=4: SDF 柔和外阴影（bounds 含四周外扩 blur_sigma，零离屏高斯近似）
        let sigma = max(in.kind_params.y, 1.0);
        let half_size = in.rect_size * 0.5;
        let inner_half = max(half_size - vec2<f32>(sigma, sigma), vec2<f32>(0.5, 0.5));
        let p = in.local_pos - half_size;
        let dist = sd_rounded_box(p, inner_half, in.corner_radii);
        // 盒外平滑衰减，盒内保持完整阴影基底
        let t = clamp(dist / sigma, 0.0, 1.0);
        let falloff = (1.0 - t) * (1.0 - t);
        let a = in.fill_color.a * falloff * uniforms.content_alpha;
        if a <= 0.001 {
            discard;
        }
        return vec4<f32>(in.fill_color.rgb, a);
    }

    if kind > 2.5 {
        // kind=3: 纵向线性渐变（fill_color -> border_color）
        let t = clamp(in.local_pos.y / max(in.rect_size.y, 1.0), 0.0, 1.0);
        let c = mix(in.fill_color, in.border_color, t);
        return vec4<f32>(c.rgb, c.a * uniforms.content_alpha);
    }

    if kind > 1.5 {
        // kind=2: 波浪下划线（SDF 正弦波，1 个 Instance 替代原 CPU 拆几十个 1px 小块）
        let amp = max(in.kind_params.y, 0.5);
        let wavelength = max(in.kind_params.z, 2.0);
        let thickness = max(in.kind_params.w, 1.0);
        let phase = in.local_pos.x * 6.28318530718 / wavelength;
        let center_y = in.rect_size.y * 0.5 + sin(phase) * amp;
        let dist = abs(in.local_pos.y - center_y) - thickness * 0.5;
        let cov = clamp(0.5 - dist, 0.0, 1.0);
        if cov <= 0.0 {
            discard;
        }
        return vec4<f32>(in.fill_color.rgb, in.fill_color.a * cov * uniforms.content_alpha);
    }

    // 圆角填充与边框
    let half_size = in.rect_size * 0.5;
    let p = in.local_pos - half_size;
    let d_outer = sd_rounded_box(p, half_size, in.corner_radii);
    let outer_alpha = clamp(0.5 - d_outer, 0.0, 1.0);
    if outer_alpha <= 0.0 {
        discard;
    }

    let bt = in.border_widths.x;
    let br = in.border_widths.y;
    let bb = in.border_widths.z;
    let bl = in.border_widths.w;
    let has_border = max(max(bt, br), max(bb, bl)) > 0.0 && in.border_color.a > 0.0;

    if !has_border {
        return vec4<f32>(in.fill_color.rgb, in.fill_color.a * outer_alpha * uniforms.content_alpha);
    }

    let inner_size = max(in.rect_size - vec2<f32>(bl + br, bt + bb), vec2<f32>(0.0, 0.0));
    let inner_center = vec2<f32>(bl, bt) + inner_size * 0.5;
    let inner_radii = max(in.corner_radii - vec4<f32>(max(bt, bl), max(bt, br), max(bb, br), max(bb, bl)), vec4<f32>(0.0));
    let d_inner = sd_rounded_box(in.local_pos - inner_center, inner_size * 0.5, inner_radii);
    let inner_alpha = clamp(0.5 - d_inner, 0.0, 1.0);

    let border_cov = max(outer_alpha - inner_alpha, 0.0);
    let fill_col = vec4<f32>(in.fill_color.rgb, in.fill_color.a * inner_alpha);
    let border_col = vec4<f32>(in.border_color.rgb, in.border_color.a * border_cov);
    let out_a = border_col.a + fill_col.a * (1.0 - border_col.a);
    if out_a <= 0.0 {
        discard;
    }
    let out_rgb = (border_col.rgb * border_col.a + fill_col.rgb * fill_col.a * (1.0 - border_col.a)) / out_a;
    return vec4<f32>(out_rgb, out_a * uniforms.content_alpha);
}
