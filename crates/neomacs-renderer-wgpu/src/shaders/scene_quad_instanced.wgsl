// Scene Graph IR v3 统一 Instanced SDF 矩形与文本装饰着色器。
// 通过 `@group(1) @binding(0)` 只读 `StorageBuffer<Transform2D>` 在 GPU 顶点阶段实时查表，
// 滚动/动画帧只需更新几十字节的变换表，静态实例缓冲零重传。
//
// kind_params.x 语义编码：
// - 0: Solid 实心矩形
// - 1: RoundedBox 圆角填充与边框（支持四边独立宽 + 顶左/右底双色 3D bevel 边框）
// - 2: Wave 波浪装饰线（SDF 正弦波抗锯齿）
// - 3: LinearGradient 线性渐变（支持任意方向与圆角裁切）
// - 4: BoxShadow SDF 柔和阴影（支持外扩与 inset）
// - 5: Dots 点状装饰线
// - 6: Dashes 虚线装饰线
// - 7: Double 双线装饰线

struct Uniforms {
    screen_size: vec2<f32>,
    time: f32,
    content_alpha: f32,
    content_scale: f32,
    _pivot_padding: f32,
    content_pivot: vec2<f32>,
}

struct Transform2D {
    m: vec4<f32>,
    offset: vec2<f32>,
    _pad: vec2<f32>,
}

@group(0) @binding(0)
var<uniform> uniforms: Uniforms;

@group(1) @binding(0)
var<storage, read> transforms: array<Transform2D>;

struct QuadInstanceInput {
    // 局部坐标 [x, y, w, h]
    @location(0) bounds: vec4<f32>,
    // 填充色（linear RGBA）
    @location(1) fill_color: vec4<f32>,
    // 顶/左边框色（或渐变止色）
    @location(2) border_color: vec4<f32>,
    // [top, right, bottom, left] 边框宽度
    @location(3) border_widths: vec4<f32>,
    // [tl, tr, br, bl] 圆角半径
    @location(4) corner_radii: vec4<f32>,
    // [kind, p1, p2, p3]
    @location(5) kind_params: vec4<f32>,
    // 右/底边框色（3D bevel 立体边框，无双色时与 border_color 相同）
    @location(6) border_color2: vec4<f32>,
    // [transform_id, opacity_bits, flags, _reserved]
    @location(7) xf_meta: vec4<u32>,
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
    @location(7) @interpolate(flat) border_color2: vec4<f32>,
    @location(8) @interpolate(flat) instance_opacity: f32,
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
    let local_pt = inst.bounds.xy + local;
    let xf_count = arrayLength(&transforms);
    let xf_idx = min(inst.xf_meta.x, max(xf_count, 1u) - 1u);
    let xf = transforms[xf_idx];
    let world = vec2<f32>(
        xf.m.x * local_pt.x + xf.m.y * local_pt.y + xf.offset.x,
        xf.m.z * local_pt.x + xf.m.w * local_pt.y + xf.offset.y,
    );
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
    out.border_color2 = inst.border_color2;
    out.instance_opacity = bitcast<f32>(inst.xf_meta.y);
    return out;
}

fn sd_rounded_box(p: vec2<f32>, half_size: vec2<f32>, radii: vec4<f32>) -> f32 {
    let r_right = select(radii.z, radii.y, p.y < 0.0);
    let r_left = select(radii.w, radii.x, p.y < 0.0);
    let r = select(r_left, r_right, p.x > 0.0);
    let q = abs(p) - half_size + vec2<f32>(r, r);
    return min(max(q.x, q.y), 0.0) + length(max(q, vec2<f32>(0.0, 0.0))) - r;
}

@fragment
fn fs_main(in: VertexOutput) -> @location(0) vec4<f32> {
    let kind = in.kind_params.x;
    let eff_alpha = uniforms.content_alpha * in.instance_opacity;

    if kind < 0.5 {
        // kind=0: 实心矩形快路径
        return vec4<f32>(in.fill_color.rgb, in.fill_color.a * eff_alpha);
    }

    if kind > 6.5 {
        // kind=7: Double 双线装饰
        let t = max(in.kind_params.y, 1.0);
        let in_top = in.local_pos.y <= t;
        let in_bot = in.local_pos.y >= (in.rect_size.y - t);
        if !in_top && !in_bot {
            discard;
        }
        return vec4<f32>(in.fill_color.rgb, in.fill_color.a * eff_alpha);
    }

    if kind > 5.5 {
        // kind=6: Dashes 虚线装饰
        let dash = max(in.kind_params.y, 2.0);
        let gap = max(in.kind_params.z, 2.0);
        let period = dash + gap;
        let m = in.local_pos.x - floor(in.local_pos.x / period) * period;
        if m > dash {
            discard;
        }
        return vec4<f32>(in.fill_color.rgb, in.fill_color.a * eff_alpha);
    }

    if kind > 4.5 {
        // kind=5: Dots 点线装饰
        let dot = max(in.kind_params.y, 1.0);
        let pitch = max(in.kind_params.z, dot * 2.0);
        let m = in.local_pos.x - floor(in.local_pos.x / pitch) * pitch;
        if m > dot {
            discard;
        }
        return vec4<f32>(in.fill_color.rgb, in.fill_color.a * eff_alpha);
    }

    if kind > 3.5 {
        // kind=4: SDF 柔和阴影
        let sigma = max(in.kind_params.y, 1.0);
        let half_size = in.rect_size * 0.5;
        let inner_half = max(half_size - vec2<f32>(sigma, sigma), vec2<f32>(0.5, 0.5));
        let p = in.local_pos - half_size;
        let dist = sd_rounded_box(p, inner_half, in.corner_radii);
        let t = clamp(dist / sigma, 0.0, 1.0);
        let falloff = (1.0 - t) * (1.0 - t);
        let a = in.fill_color.a * falloff * eff_alpha;
        if a <= 0.001 {
            discard;
        }
        return vec4<f32>(in.fill_color.rgb, a);
    }

    if kind > 2.5 {
        // kind=3: 线性渐变（支持任意方向与圆角）
        let half_size = in.rect_size * 0.5;
        let p = in.local_pos - half_size;
        let d_outer = sd_rounded_box(p, half_size, in.corner_radii);
        let outer_alpha = clamp(0.5 - d_outer, 0.0, 1.0);
        if outer_alpha <= 0.0 {
            discard;
        }
        let uv = vec2<f32>(
            in.local_pos.x / max(in.rect_size.x, 1.0),
            in.local_pos.y / max(in.rect_size.y, 1.0),
        );
        let dir = vec2<f32>(in.kind_params.y, in.kind_params.z);
        let dir_len2 = max(dot(dir, dir), 1e-4);
        let t = clamp(dot(uv, dir) / dir_len2, 0.0, 1.0);
        let c = mix(in.fill_color, in.border_color, t);
        return vec4<f32>(c.rgb, c.a * outer_alpha * eff_alpha);
    }

    if kind > 1.5 {
        // kind=2: 波浪装饰线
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
        return vec4<f32>(in.fill_color.rgb, in.fill_color.a * cov * eff_alpha);
    }

    // kind=1: 圆角填充与四边边框（支持顶左 border_color / 右底 border_color2 双色 3D bevel）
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
    let has_border = max(max(bt, br), max(bb, bl)) > 0.0
        && (in.border_color.a > 0.0 || in.border_color2.a > 0.0);

    if !has_border {
        return vec4<f32>(in.fill_color.rgb, in.fill_color.a * outer_alpha * eff_alpha);
    }

    let inner_size = max(in.rect_size - vec2<f32>(bl + br, bt + bb), vec2<f32>(0.0, 0.0));
    let inner_center = vec2<f32>(bl, bt) + inner_size * 0.5;
    let inner_radii = max(
        in.corner_radii - vec4<f32>(max(bt, bl), max(bt, br), max(bb, br), max(bb, bl)),
        vec4<f32>(0.0),
    );
    let d_inner = sd_rounded_box(in.local_pos - inner_center, inner_size * 0.5, inner_radii);
    let inner_alpha = clamp(0.5 - d_inner, 0.0, 1.0);

    // 按对角线切分顶/左与右/底边色（兼容 released-button / pressed-button 3D 边框）
    let nx = in.local_pos.x / max(in.rect_size.x, 1.0);
    let ny = in.local_pos.y / max(in.rect_size.y, 1.0);
    let chosen_border = select(in.border_color2, in.border_color, (nx + ny) <= 1.0);

    let border_cov = max(outer_alpha - inner_alpha, 0.0);
    let fill_col = vec4<f32>(in.fill_color.rgb, in.fill_color.a * inner_alpha);
    let border_col = vec4<f32>(chosen_border.rgb, chosen_border.a * border_cov);
    let out_a = border_col.a + fill_col.a * (1.0 - border_col.a);
    if out_a <= 0.0 {
        discard;
    }
    let out_rgb = (border_col.rgb * border_col.a + fill_col.rgb * fill_col.a * (1.0 - border_col.a)) / out_a;
    return vec4<f32>(out_rgb, out_a * eff_alpha);
}
