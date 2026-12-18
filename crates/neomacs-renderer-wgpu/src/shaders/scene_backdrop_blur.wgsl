// Scene Graph IR v3 局部可分离高斯模糊着色器（供 BackdropNode 毛玻璃与 EffectNode 高斯模糊复用）。
// 通过 9-tap 可分离核完成水平/垂直两趟模糊，并支持圆角 SDF 边缘裁切回写。

struct BlurParams {
    // [dst_x, dst_y, dst_w, dst_h]（归一化至当前目标尺寸，或像素尺寸配合 target_size）
    dst_rect: vec4<f32>,
    // [u_min, v_min, u_max, v_max] 源纹理有效区域 UV
    uv_rect: vec4<f32>,
    // [dir_x, dir_y, radius_px, target_w]
    step_and_target: vec4<f32>,
    // [target_h, opacity, r_tl, r_tr]
    size_and_radii0: vec4<f32>,
    // [r_br, r_bl, tex_w, tex_h]
    radii1_and_tex: vec4<f32>,
}

@group(0) @binding(0)
var<uniform> params: BlurParams;

@group(1) @binding(0)
var src_texture: texture_2d<f32>;
@group(1) @binding(1)
var src_sampler: sampler;

struct VertexOutput {
    @builtin(position) clip_position: vec4<f32>,
    @location(0) local_px: vec2<f32>,
    @location(1) tex_uv: vec2<f32>,
}

@vertex
fn vs_main(@builtin(vertex_index) vid: u32) -> VertexOutput {
    var corner = vec2<f32>(0.0, 0.0);
    switch vid {
        case 0u: { corner = vec2<f32>(0.0, 0.0); }
        case 1u: { corner = vec2<f32>(1.0, 0.0); }
        case 2u: { corner = vec2<f32>(1.0, 1.0); }
        case 3u: { corner = vec2<f32>(0.0, 0.0); }
        case 4u: { corner = vec2<f32>(1.0, 1.0); }
        default: { corner = vec2<f32>(0.0, 1.0); }
    }

    let local_px = corner * params.dst_rect.zw;
    let pos = params.dst_rect.xy + local_px;
    let target_w = max(params.step_and_target.w, 1.0);
    let target_h = max(params.size_and_radii0.x, 1.0);
    let x = (pos.x / target_w) * 2.0 - 1.0;
    let y = 1.0 - (pos.y / target_h) * 2.0;

    let uv = mix(params.uv_rect.xy, params.uv_rect.zw, corner);

    var out: VertexOutput;
    out.clip_position = vec4<f32>(x, y, 0.0, 1.0);
    out.local_px = local_px;
    out.tex_uv = uv;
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
    let radii = vec4<f32>(
        params.size_and_radii0.z,
        params.size_and_radii0.w,
        params.radii1_and_tex.x,
        params.radii1_and_tex.y,
    );
    var edge_alpha = 1.0;
    if max(max(radii.x, radii.y), max(radii.z, radii.w)) > 0.0 {
        let half_size = params.dst_rect.zw * 0.5;
        let d = sd_rounded_box(in.local_px - half_size, half_size, radii);
        edge_alpha = clamp(0.5 - d, 0.0, 1.0);
        if edge_alpha <= 0.0 {
            discard;
        }
    }

    let radius = max(params.step_and_target.z, 0.0);
    let tex_size = vec2<f32>(
        max(params.radii1_and_tex.z, 1.0),
        max(params.radii1_and_tex.w, 1.0),
    );
    let dir = params.step_and_target.xy / tex_size;
    let uv_min = params.uv_rect.xy + vec2<f32>(0.5, 0.5) / tex_size;
    let uv_max = max(uv_min, params.uv_rect.zw - vec2<f32>(0.5, 0.5) / tex_size);

    if radius <= 0.05 {
        let c = textureSample(src_texture, src_sampler, clamp(in.tex_uv, uv_min, uv_max));
        return vec4<f32>(c.rgb, c.a * params.size_and_radii0.y * edge_alpha);
    }

    // 9-tap 可分离高斯近似（步长随 radius 缩放）
    let step_scale = radius * 0.25;
    let w0 = 0.2270270270;
    let w1 = 0.1945945946;
    let w2 = 0.1216216216;
    let w3 = 0.0540540541;
    let w4 = 0.0162162162;

    var sum = textureSample(src_texture, src_sampler, clamp(in.tex_uv, uv_min, uv_max)) * w0;
    let o1 = dir * (1.0 * step_scale);
    let o2 = dir * (2.0 * step_scale);
    let o3 = dir * (3.0 * step_scale);
    let o4 = dir * (4.0 * step_scale);

    sum += textureSample(src_texture, src_sampler, clamp(in.tex_uv + o1, uv_min, uv_max)) * w1;
    sum += textureSample(src_texture, src_sampler, clamp(in.tex_uv - o1, uv_min, uv_max)) * w1;
    sum += textureSample(src_texture, src_sampler, clamp(in.tex_uv + o2, uv_min, uv_max)) * w2;
    sum += textureSample(src_texture, src_sampler, clamp(in.tex_uv - o2, uv_min, uv_max)) * w2;
    sum += textureSample(src_texture, src_sampler, clamp(in.tex_uv + o3, uv_min, uv_max)) * w3;
    sum += textureSample(src_texture, src_sampler, clamp(in.tex_uv - o3, uv_min, uv_max)) * w3;
    sum += textureSample(src_texture, src_sampler, clamp(in.tex_uv + o4, uv_min, uv_max)) * w4;
    sum += textureSample(src_texture, src_sampler, clamp(in.tex_uv - o4, uv_min, uv_max)) * w4;

    return vec4<f32>(sum.rgb, sum.a * params.size_and_radii0.y * edge_alpha);
}
