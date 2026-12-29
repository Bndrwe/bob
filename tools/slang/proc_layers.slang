// Bob Slang canonical 3D procedural material layers (infinite-resolution object/world-space).
// MIT License. Zero external dependencies. Compiles to Metal MSL and Vulkan SPIR-V.
module proc_layers;

import shared;

public struct Voronoi3D {
    public float f1;
    public float f2_f1;
    public float cell_id;
    public float3 edge_grad;
};

public struct Proc3DOut {
    public float3 albedo;
    public float3 normal;
    public float roughness;
    public float ao;
};

// Pillar 2: Coupled Macro -> Meso -> Micro parametric surface context.
public struct SurfaceContext {
    public float elevation, macro_slope, macro_moisture, weathering;
    public float3 strata_dir;
    public float local_slope, curvature, grain_height, pore_roughness, moisture_film;
};

// Pillar 1: Nyquist band-limiting weight w_i = smoothstep(0.5*fp, 2.0*fp, 1/f_i).
public float band_weight(float freq_world, float fp) {
    return fp <= 1e-7f ? 1.0f : smoothstep(0.5f * fp, 2.0f * fp, 1.0f / max(freq_world, 1e-5f));
}

// Pillar 1: Specular AA roughness inflation (Kaplanyan/Tokuyoshi 2019 + Filament).
public float specular_aa_roughness(float rough, float filtered_var, float k) {
    float a = rough * rough;
    return clamp(sqrt(sqrt(clamp(a * a + k * max(filtered_var, 0.0f), 0.002f, 1.0f))), 0.04f, 0.98f);
}

public SurfaceContext make_surface_context(float3 p, float3 N, float3 params) {
    SurfaceContext c;
    c.elevation = p.z; c.macro_slope = saturate(N.z);
    c.weathering = saturate(params.x); c.macro_moisture = saturate(params.y);
    float ca = cos(params.z), sa = sin(params.z);
    float3 sd = unit(float3(0.12f, -0.08f, 0.989f));
    c.strata_dir = unit(float3(sd.x * ca + sd.z * sa, sd.y, -sd.x * sa + sd.z * ca));
    c.local_slope = N.z; c.curvature = 0.0f; c.grain_height = 0.5f;
    c.pore_roughness = 0.90f; c.moisture_film = 0.0f;
    return c;
}

static void apply_surface_context(inout SurfaceContext ctx, inout float3 col, inout float rough,
                                  float crevice, float ridge_v, float macro_v, float grain_h, float fvar) {
    ctx.curvature = clamp((ridge_v - macro_v) * 1.6f - crevice * 0.65f, -1.0f, 1.0f);
    ctx.grain_height = saturate(grain_h);
    float edge_wear = smoothstep(0.06f, 0.52f, ctx.curvature) * ctx.weathering;
    float concave = saturate(-ctx.curvature * 0.85f + crevice * 0.70f);
    float up_mask = smoothstep(0.28f, 0.78f, ctx.local_slope);
    if (ctx.weathering > 1e-4f) {
        col = lerp(col, max(col * 1.48f, float3(0.26f, 0.25f, 0.23f)), edge_wear * 0.52f);
        float moss_w = saturate(concave * up_mask * ctx.weathering * 1.15f);
        col = lerp(col, float3(0.085f, 0.118f, 0.032f) * (0.82f + 0.36f * ctx.grain_height), moss_w * 0.74f);
        rough = clamp(rough + edge_wear * 0.04f + moss_w * 0.05f, 0.04f, 0.98f);
    }
    if (ctx.macro_moisture > 1e-4f) {
        float wet = saturate(ctx.macro_moisture * (0.72f + 0.45f * concave));
        col *= lerp(1.0f, 0.45f, wet);
        ctx.moisture_film = saturate(ctx.macro_moisture * (0.50f + 0.70f * concave + 0.32f * up_mask - 0.22f * edge_wear));
        float wet_r = clamp(0.14f + 0.14f * ctx.grain_height, 0.12f, 0.32f);
        rough = lerp(rough, wet_r, smoothstep(0.18f, 0.82f, ctx.moisture_film) * 0.88f);
    }
    rough = specular_aa_roughness(rough, fvar, 0.22f);
    ctx.pore_roughness = rough;
}

static float3 ramp3(float3 a, float3 b, float3 c, float t) {
    return t < 0.5f ? lerp(a, b, t * 2.0f) : lerp(b, c, (t - 0.5f) * 2.0f);
}

static Proc3DOut mk_out(float3 a, float3 n, float r, float ao) {
    Proc3DOut o; o.albedo = max(a, float3(0.005f)); o.normal = n; o.roughness = r; o.ao = ao; return o;
}

static uint pcg_u32(uint v) {
    uint s = v * 747796405u + 2891336453u;
    uint w = ((s >> ((s >> 28u) + 4u)) ^ s) * 277803737u;
    return (w >> 22u) ^ w;
}

static Mat3 proc_rot_m() {
    Mat3 m; m.c0 = float3(0.0f, -0.8f, -0.6f); m.c1 = float3(0.8f, 0.36f, -0.48f); m.c2 = float3(0.6f, -0.48f, 0.64f); return m;
}

static Mat3 mat3_compose(Mat3 a, Mat3 b) {
    Mat3 o; o.c0 = mat3_mul(a, b.c0); o.c1 = mat3_mul(a, b.c1); o.c2 = mat3_mul(a, b.c2); return o;
}

public float hash31(int3 p, uint seed) {
    uint h = pcg_u32(uint(p.x) ^ pcg_u32(uint(p.y) ^ pcg_u32(uint(p.z) ^ seed)));
    return float(h & 0x00FFFFFFu) * (1.0f / 16777216.0f);
}

public float3 hash3(int3 p, uint seed) {
    uint h0 = pcg_u32(uint(p.x) ^ pcg_u32(uint(p.y) ^ pcg_u32(uint(p.z) ^ seed)));
    uint h1 = pcg_u32(h0 ^ 0x9E3779B9u), h2 = pcg_u32(h1 ^ 0x85EBCA6Bu);
    return float3(float(h0 & 0x00FFFFFFu), float(h1 & 0x00FFFFFFu), float(h2 & 0x00FFFFFFu)) * (1.0f / 16777216.0f);
}

// C2 quintic 3D value noise with exact analytical gradient: float4(value, dF/dx, dF/dy, dF/dz).
public float4 value_noise_3d(float3 p, uint seed) {
    float3 i = floor(p), f = p - i;
    int3 ci = int3(int(i.x), int(i.y), int(i.z));
    float3 u = f * f * f * (f * (f * 6.0f - 15.0f) + 10.0f);
    float3 du = 30.0f * f * f * (f * (f - 2.0f) + 1.0f);
    float a = hash31(ci + int3(0, 0, 0), seed), b = hash31(ci + int3(1, 0, 0), seed);
    float c = hash31(ci + int3(0, 1, 0), seed), d = hash31(ci + int3(1, 1, 0), seed);
    float e = hash31(ci + int3(0, 0, 1), seed), g = hash31(ci + int3(1, 0, 1), seed);
    float h = hash31(ci + int3(0, 1, 1), seed), k = hash31(ci + int3(1, 1, 1), seed);
    float k0 = a, k1 = b - a, k2 = c - a, k3 = e - a;
    float k4 = a - b - c + d, k5 = a - c - e + h, k6 = a - b - e + g, k7 = -a + b + c - d + e - g - h + k;
    float val = k0 + k1 * u.x + k2 * u.y + k3 * u.z + k4 * u.x * u.y + k5 * u.y * u.z + k6 * u.z * u.x + k7 * u.x * u.y * u.z;
    float3 grad = du * float3(k1 + k4 * u.y + k6 * u.z + k7 * u.y * u.z, k2 + k5 * u.z + k4 * u.x + k7 * u.z * u.x, k3 + k6 * u.x + k5 * u.y + k7 * u.x * u.y);
    return float4(val, grad.x, grad.y, grad.z);
}

// Multi-octave 3D FBM (standard or ridged) with footprint band-limiting and exact analytical gradient.
static float4 fbm_3d_core(float3 p, uint octaves, float lacunarity, float gain, uint seed, bool ridged,
                          float base_freq, float fp_sc, inout float fvar) {
    Mat3 R = proc_rot_m(), acc;
    acc.c0 = float3(1.0f, 0.0f, 0.0f); acc.c1 = float3(0.0f, 1.0f, 0.0f); acc.c2 = float3(0.0f, 0.0f, 1.0f);
    float val = 0.0f, amp = 0.5f, freq = 1.0f, norm = 0.0f;
    float3 grad = float3(0.0f), q = p;
    for (uint i = 0u; i < octaves; ++i) {
        float w = band_weight(base_freq * freq, fp_sc);
        if (w > 1e-4f) {
            float4 n = value_noise_3d(q, seed + i * 1013u);
            float nv = n.x, dg = 1.0f;
            if (ridged) {
                float c = 2.0f * nv - 1.0f, r = 1.0f - abs(c);
                nv = r * r; dg = -4.0f * r * (c >= 0.0f ? 1.0f : -1.0f);
            }
            val += amp * lerp(0.5f, nv, w);
            grad += (amp * freq * dg * w) * mat3_tmul(acc, n.yzw);
        } else {
            val += amp * 0.5f;
        }
        fvar += (1.0f - w) * amp * amp;
        norm += amp;
        q = mat3_mul(R, q) * lacunarity + float3(13.7f, 29.3f, 7.1f);
        acc = mat3_compose(R, acc);
        amp *= gain; freq *= lacunarity;
    }
    float inv = 1.0f / max(norm, 1e-6f);
    return float4(val * inv, grad.x * inv, grad.y * inv, grad.z * inv);
}

public float4 fbm_3d_grad(float3 p, uint octaves, float lacunarity, float gain, uint seed) {
    float fv = 0.0f;
    return fbm_3d_core(p, octaves, lacunarity, gain, seed, false, 1.0f, 0.0f, fv);
}

// Exact Euclidean distance to Voronoi 3D bisector planes (sharp crystalline cleavage, zero bubbles).
public Voronoi3D voronoi_3d_f2_f1(float3 p, float jitter, uint seed) {
    float3 fl = floor(p), fr = p - fl, mr = float3(0.0f), egrad = float3(0.0f);
    int3 base = int3(int(fl.x), int(fl.y), int(fl.z)), best_c = int3(0, 0, 0);
    float d1 = 8.0f, edge = 8.0f;
    for (int z = -1; z <= 1; ++z) for (int y = -1; y <= 1; ++y) for (int x = -1; x <= 1; ++x) {
        int3 g = int3(x, y, z);
        float3 r = float3(float(x), float(y), float(z)) + hash3(base + g, seed) * jitter + (0.5f - 0.5f * jitter) - fr;
        float d = dot(r, r);
        if (d < d1) { d1 = d; mr = r; best_c = g; }
    }
    for (int z = -1; z <= 1; ++z) for (int y = -1; y <= 1; ++y) for (int x = -1; x <= 1; ++x) {
        int3 g = int3(x, y, z);
        if (g.x == best_c.x && g.y == best_c.y && g.z == best_c.z) continue;
        float3 r = float3(float(x), float(y), float(z)) + hash3(base + g, seed) * jitter + (0.5f - 0.5f * jitter) - fr;
        float3 diff = r - mr;
        float len2 = dot(diff, diff);
        if (len2 > 1e-8f) {
            float3 dir = diff * rsqrt(len2);
            float dist = dot(0.5f * (mr + r), dir);
            if (dist < edge) { edge = dist; egrad = -dir; }
        }
    }
    Voronoi3D o; o.f1 = sqrt(max(d1, 0.0f)); o.f2_f1 = max(edge, 0.0f);
    o.cell_id = hash31(base + best_c, seed + 577u); o.edge_grad = egrad; return o;
}

// 2-scale 3D domain warp to break synthetic straight lines.
public float3 domain_warp_3d(float3 p, float amp1, float freq1, float amp2, float freq2, uint seed) {
    float3 q1 = p * freq1, p1 = p;
    for (uint c = 0u; c < 3u; ++c)
        p1[c] += (value_noise_3d(q1 + float3(31.4f, 17.2f, 5.8f) * float(c), seed + 11u + c * 18u).x - 0.5f) * amp1;
    float3 q2 = p1 * freq2, p2 = p1;
    for (uint c = 0u; c < 3u; ++c)
        p2[c] += (value_noise_3d(q2 + float3(11.3f, 53.7f, 23.1f) * float(c), seed + 61u + c * 18u).x - 0.5f) * amp2;
    return p2;
}

// Reoriented Normal Mapping (tangent-space blend).
public float3 rnm_blend(float3 n1, float3 n2) {
    float3 t = n1 + float3(0.0f, 0.0f, 1.0f), u = n2 * float3(-1.0f, -1.0f, 1.0f);
    return unit(t * dot(t, u) - u * t.z);
}

// Physical height-based layer blend (prevents muddy linear alpha transitions).
public float height_lerp(float h_a, float h_b, float mask, float contrast) {
    float ma = h_a + (1.0f - mask), mb = h_b + mask;
    float mx = max(ma, mb) - max(contrast, 1e-3f);
    float wa = max(ma - mx, 0.0f), wb = max(mb - mx, 0.0f);
    return wb / max(wa + wb, 1e-5f);
}

// Analytical 3D tangent-projected normal perturbation (preserves crisp 1-3mm dry rock edges).
public float3 perturb_normal_3d(float3 N, float3 grad, float strength) {
    float3 delta = (grad - N * dot(grad, N)) * strength;
    float len = length(delta);
    if (len > 0.68f) delta *= (0.68f / len);
    return unit(N - delta);
}

// 1. Stratified matte mineral granite in 3D (band-limited + SurfaceContext Macro->Meso->Micro).
public Proc3DOut eval_proc3d_granite_ex(float3 p, float3 N, float seed, float scale, float strength, float fp,
                                        float3 ctx_params = float3(0.0f)) {
    uint s0 = uint(int(floor(seed * 131.0f))) ^ 0x51A7E31Du;
    float sc = max(scale, 1e-3f), fp_sc = max(fp, 0.0f) * sc, fvar = 0.0f;
    SurfaceContext ctx = make_surface_context(p, N, ctx_params);
    float3 ps = p * sc, pw = domain_warp_3d(ps, 0.16f, 1.9f, 0.048f, 6.2f, s0);
    float w_mw = band_weight(22.0f, fp_sc);
    float4 micro_w = w_mw > 1e-4f ? value_noise_3d(ps * 22.0f, s0 + 61u) : float4(0.5f, 0.0f, 0.0f, 0.0f);
    float z_bed = dot(pw, ctx.strata_dir) + (micro_w.x - 0.5f) * 0.042f * w_mw;
    float4 macro_fbm = fbm_3d_core(pw * 2.4f, 3u, 2.05f, 0.52f, s0 + 19u, false, 2.4f, fp_sc, fvar);
    float4 strata_n = fbm_3d_core(float3(pw.x * 1.8f, pw.y * 1.8f, z_bed * 7.2f), 3u, 2.05f, 0.55f, s0 + 43u, false, 4.5f, fp_sc, fvar);
    float4 ridge_m = fbm_3d_core(pw * 6.5f, 4u, 2.12f, 0.52f, s0 + 211u, true, 6.5f, fp_sc, fvar);
    float4 fw1 = value_noise_3d(pw * 9.5f, s0 + 89u), fw2 = value_noise_3d(pw * 21.0f + float3(7.3f, 19.1f, 3.7f), s0 + 137u);
    float3 fp_v = pw + fw1.yzw * 0.032f + float3(fw1.x - 0.5f, fw2.x - 0.5f, (fw1.x + fw2.x) * 0.5f - 0.5f) * 0.18f;
    Voronoi3D v1 = voronoi_3d_f2_f1(float3(fp_v.x * 3.8f, fp_v.y * 3.8f, dot(fp_v, ctx.strata_dir) * 9.5f), 0.92f, s0 + 71u);
    float stress = smoothstep(0.45f, 0.75f, macro_fbm.x * 0.65f + ridge_m.x * 0.35f);
    float crack = (1.0f - smoothstep(0.0f, 0.040f, v1.f2_f1)) * stress;
    float strata_brk = (v1.f2_f1 - 0.25f) * 0.55f + (micro_w.x - 0.5f) * 0.45f * w_mw;
    float bed_ledge = smoothstep(-0.82f, 0.82f, sin((z_bed * 6.5f + macro_fbm.x * 2.6f + strata_brk) * 6.2831853f));
    float bed_seam = smoothstep(0.78f, 0.96f, abs(strata_n.x * 2.0f - 1.0f)) * smoothstep(0.35f, 0.75f, macro_fbm.x) * smoothstep(0.02f, 0.16f, v1.f2_f1);
    float crevice = saturate(crack * 0.68f + bed_seam * 0.40f + (1.0f - ridge_m.x) * 0.25f);
    float ao = 1.0f - crevice * 0.50f;
    float aa1 = band_weight(72.0f, fp_sc), aa2 = band_weight(195.0f, fp_sc), aa3 = band_weight(480.0f, fp_sc);
    fvar += (1.0f - aa1) * 0.12f + (1.0f - aa2) * 0.18f + (1.0f - aa3) * 0.14f;
    float4 g1 = aa1 > 1e-4f ? value_noise_3d(ps * 72.0f, s0 + 307u) : float4(0.5f, 0.0f, 0.0f, 0.0f);
    float4 g2 = aa2 > 1e-4f ? value_noise_3d(ps * 195.0f, s0 + 409u) : float4(0.5f, 0.0f, 0.0f, 0.0f);
    float4 g3 = aa3 > 1e-4f ? value_noise_3d(ps * 480.0f, s0 + 521u) : float4(0.5f, 0.0f, 0.0f, 0.0f);
    float speck = (g1.x - 0.5f) * 0.34f * aa1 + (g2.x - 0.5f) * 0.42f * aa2 + (g3.x - 0.5f) * 0.36f * aa3;
    float quartz = smoothstep(0.65f, 0.83f, g2.x * 0.45f + g3.x * 0.55f) * aa2;
    float biotite = smoothstep(0.67f, 0.85f, (1.0f - g2.x) * 0.45f + (1.0f - g3.x) * 0.55f) * aa2;
    float macro_t = saturate(macro_fbm.x * 0.48f + ridge_m.x * 0.34f + bed_ledge * 0.18f);
    float3 col = ramp3(float3(0.068f, 0.064f, 0.058f), float3(0.145f, 0.138f, 0.126f), float3(0.245f, 0.234f, 0.214f), macro_t);
    col *= lerp(float3(0.95f, 0.97f, 1.02f), float3(1.04f, 1.00f, 0.95f), bed_ledge) * (1.0f + speck * 0.65f);
    col = lerp(col, float3(0.395f, 0.382f, 0.358f), quartz * 0.52f);
    col = lerp(col, float3(0.024f, 0.022f, 0.020f), biotite * 0.58f);
    col = lerp(col * ao, float3(0.034f, 0.032f, 0.029f), crack * 0.46f + bed_seam * 0.24f);
    float3 strata_grad = strata_n.yzw * float3(1.8f, 1.8f, 6.2f) * 0.026f + micro_w.yzw * (22.0f * 0.0022f * w_mw);
    float3 crack_g = v1.edge_grad * float3(3.8f, 3.8f, 9.5f) * (crack * 0.12f * band_weight(12.0f, fp_sc));
    float3 micro_g = g1.yzw * (72.0f * 0.0026f * aa1) + g2.yzw * (195.0f * 0.0015f * aa2) + g3.yzw * (480.0f * 0.00080f * aa3);
    float rough = clamp(0.87f + 0.04f * (1.0f - quartz) + 0.05f * crevice + speck * 0.03f, 0.84f, 0.96f);
    apply_surface_context(ctx, col, rough, crevice, ridge_m.x, macro_fbm.x, 0.5f + speck, fvar);
    return mk_out(max(col, float3(0.006f)), perturb_normal_3d(N, strata_grad + ridge_m.yzw * (6.5f * 0.028f) + crack_g + micro_g, strength), rough, ao);
}

public Proc3DOut eval_proc3d_granite(float3 p, float3 N, float seed) {
    return eval_proc3d_granite_ex(p, N, seed, 1.0f, 0.85f, 0.0f);
}

// 2. Dry Earth & 3D Angular Gravel (0 PNG, infinite resolution, 2-scale 3D Voronoi pebbles + anti-tiling).
public Proc3DOut eval_proc3d_soil_gravel_ex(float3 p, float3 N, float seed, float scale, float strength, float fp,
                                            float3 ctx_params = float3(0.0f)) {
    uint s0 = uint(int(floor(seed * 131.0f))) ^ 0x3D71C9A5u;
    float sc = max(scale, 1e-3f), fp_sc = max(fp, 0.0f) * sc, fvar = 0.0f;
    SurfaceContext ctx = make_surface_context(p, N, ctx_params);
    float3 ps = p * sc, pw = domain_warp_3d(ps, 0.22f, 0.85f, 0.06f, 2.8f, s0);
    float4 m1 = fbm_3d_core(pw * 0.85f, 3u, 2.07f, 0.52f, s0 + 17u, false, 0.85f, fp_sc, fvar);
    float4 m2 = fbm_3d_core(pw * 3.6f, 3u, 2.11f, 0.54f, s0 + 53u, false, 3.6f, fp_sc, fvar);
    float aa1 = band_weight(68.0f, fp_sc), aa2 = band_weight(210.0f, fp_sc);
    fvar += (1.0f - aa1) * 0.14f + (1.0f - aa2) * 0.16f;
    Voronoi3D v1 = voronoi_3d_f2_f1(ps * 22.0f + pw * 0.5f, 0.90f, s0 + 101u);
    float p1_pres = smoothstep(0.46f, 0.58f, v1.cell_id);
    float peb1 = smoothstep(0.05f, 0.16f, v1.f2_f1) * smoothstep(0.50f, 0.20f, v1.f1) * p1_pres;
    Voronoi3D v2 = voronoi_3d_f2_f1(ps * 68.0f, 0.92f, s0 + 173u);
    float p2_pres = smoothstep(0.38f, 0.52f, v2.cell_id);
    float peb2 = smoothstep(0.04f, 0.14f, v2.f2_f1) * smoothstep(0.50f, 0.18f, v2.f1) * p2_pres * aa1;
    float4 sand = aa2 > 1e-4f ? value_noise_3d(ps * 210.0f, s0 + 257u) : float4(0.5f, 0.0f, 0.0f, 0.0f);
    float soil_t = saturate(m1.x * 0.58f + m2.x * 0.42f);
    float3 col = ramp3(float3(0.055f, 0.043f, 0.030f), float3(0.132f, 0.102f, 0.068f), float3(0.228f, 0.184f, 0.130f), soil_t);
    col *= 1.0f + (sand.x - 0.5f) * 0.28f * aa2;
    col = lerp(col, lerp(float3(0.085f, 0.080f, 0.072f), float3(0.305f, 0.282f, 0.248f), frac(v1.cell_id * 7.31f)), peb1 * 0.94f);
    col = lerp(col, lerp(float3(0.105f, 0.098f, 0.088f), float3(0.325f, 0.302f, 0.268f), frac(v2.cell_id * 11.17f)), peb2 * (1.0f - peb1 * 0.7f) * 0.86f);
    float peb_rim = smoothstep(0.62f, 0.32f, v1.f1) * (1.0f - peb1) * p1_pres;
    float ao = saturate(1.0f - peb_rim * 0.44f - (1.0f - m2.x) * 0.18f);
    float3 g = m1.yzw * (0.85f * 0.028f) + m2.yzw * (3.6f * 0.026f) + v1.edge_grad * (peb1 * 0.65f) + v2.edge_grad * (peb2 * 0.38f) + sand.yzw * (210.0f * 0.0016f * aa2);
    float rough = clamp(0.94f - peb1 * 0.08f - peb2 * 0.04f + (sand.x - 0.5f) * 0.04f, 0.84f, 0.98f);
    col *= ao;
    apply_surface_context(ctx, col, rough, 1.0f - ao, m2.x, m1.x, sand.x, fvar);
    return mk_out(max(col, float3(0.006f)), perturb_normal_3d(N, g, strength), rough, saturate(ao * 0.65f + max(peb1, peb2 * 0.6f) * 0.35f));
}

// 3. Raymarched Volumetric Shell Texturing (16 layers, fine high-density blades, 0 extra tris).
// Fine tapering, h^2 droop, deep Root AO, Ground Color Blend at root, and warm Backlit SSS at tips.
public Proc3DOut eval_shell_groundcover(
    float3 p, float3 N, float3 d, float3 base_albedo, float3 base_normal, float base_rough,
    float cov, float shell_h, float strand_freq, float clump_freq, float bend,
    float3 col_root, float3 col_mid, float3 col_tip, float3 col_dry,
    float dry_mix, float fp, uint seed)
{
    if (cov <= 0.02f) return mk_out(base_albedo, base_normal, base_rough, 1.0f);
    float ndv = max(-dot(d, N), 0.18f);
    float3 step_t = (d - N * dot(d, N)) / ndv;
    float st_len = length(step_t);
    if (st_len > 1.85f) step_t *= (1.85f / st_len);

    float far_fade = saturate((fp * strand_freq - 0.85f) * 0.85f);
    float3 avg_c = lerp(col_mid, col_dry, dry_mix * 0.45f) * lerp(0.52f, 0.94f, cov);
    if (far_fade >= 0.99f)
        return mk_out(lerp(base_albedo, avg_c, cov), unit(lerp(base_normal, N, cov * 0.6f)), lerp(base_rough, 0.90f, cov), 1.0f);

    float4 cn = value_noise_3d(p * clump_freq, seed + 29u), wn = value_noise_3d(p * (clump_freq * 2.4f), seed + 41u);
    float2 bend_dir = float2(cn.x - 0.5f, cn.y - 0.5f) * (bend * shell_h);
    float2 warp_uv = float2(wn.x - 0.5f, wn.y - 0.5f) * 1.45f;
    bool hit = false;
    float hit_h = 0.0f, hit_id = 0.0f;
    float2 hit_off = float2(0.0f);
    const uint LAYERS = 16u;
    float jh = (hash31(int3(int(floor(p.x * 4096.0f)), int(floor(p.y * 4096.0f)), int(floor(p.z * 4096.0f))), seed + 61u) - 0.5f) * (1.0f / float(LAYERS));
    for (uint i = 0u; i < LAYERS; ++i) {
        float h = saturate(1.0f - (float(i) + 0.5f) * (1.0f / float(LAYERS)) + jh);
        float3 sp = p - step_t * (h * shell_h);
        float2 uv = (sp.xy + bend_dir * (h * h)) * strand_freq + warp_uv;
        float2 bf = floor(uv - 0.5f), best_off = float2(0.0f);
        float best_d = 10.0f, best_id = 0.0f;
        for (int oy = 0; oy <= 1; ++oy) for (int ox = 0; ox <= 1; ++ox) {
            int2 c = int2(int(bf.x) + ox, int(bf.y) + oy);
            float3 rnd = hash3(int3(c.x, c.y, 0), seed + 7u);
            float2 dl = uv - (float2(float(c.x), float(c.y)) + 0.10f + 0.80f * rnd.xy);
            float ang = rnd.z * 6.2831853f, ca = cos(ang), sa = sin(ang);
            float2 rot_d = float2(dl.x * ca + dl.y * sa, (-dl.x * sa + dl.y * ca) * 2.45f);
            float d2 = dot(rot_d, rot_d);
            if (d2 < best_d) { best_d = d2; best_id = rnd.z; best_off = dl; }
        }
        float h_max = cov * (0.26f + 0.74f * best_id);
        float r_tip = (0.30f + 0.15f * frac(best_id * 13.7f)) * (1.0f - h * 0.86f);
        if (h <= h_max && best_d < r_tip * r_tip) {
            hit = true; hit_h = h; hit_id = best_id; hit_off = best_off / max(r_tip, 1e-3f); break;
        }
    }
    if (hit) {
        float root_ao = lerp(0.14f, 1.0f, pow(hit_h, 1.45f));
        float is_dry = smoothstep(1.0f - dry_mix, 1.0f, frac(hit_id * 5.31f));
        float3 fcol = hit_h < 0.5f ? lerp(col_root, col_mid, hit_h * 2.0f) : lerp(col_mid, col_tip, (hit_h - 0.5f) * 2.0f);
        fcol = lerp(fcol, col_dry, is_dry * (0.45f + 0.55f * hit_h));
        fcol = lerp(base_albedo * 0.85f, fcol, smoothstep(0.0f, 0.30f, hit_h));
        float sss = pow(hit_h, 1.8f) * (0.22f + 0.68f * saturate(1.0f - ndv));
        fcol = fcol * root_ao + col_tip * (sss * 0.34f);
        float3 sn = unit(N + float3(hit_off.x, hit_off.y, 0.0f) * 0.40f);
        if (far_fade > 0.0f) {
            fcol = lerp(fcol, lerp(base_albedo, avg_c, cov), far_fade);
            sn = unit(lerp(sn, N, far_fade));
        }
        return mk_out(fcol, sn, lerp(0.92f, 0.78f, hit_h * 0.6f), root_ao);
    }
    float sub_ao = lerp(1.0f, 0.46f, cov);
    return mk_out(base_albedo * sub_ao, base_normal, base_rough, sub_ao);
}

// 4a/4b/5. Public biome entrypoints (forward to unified dispatcher so MSL/SPIR-V shares 1 shell & soil call site).
public Proc3DOut eval_proc3d_granite_moss_ex(float3 p, float3 N, float3 d, float seed, float scale, float strength, float fp) {
    return eval_proc3d_layer(15u, p, N, d, seed, scale, strength, fp);
}
public Proc3DOut eval_proc3d_meadow_turf_ex(float3 p, float3 N, float3 d, float seed, float scale, float strength, float fp) {
    return eval_proc3d_layer(16u, p, N, d, seed, scale, strength, fp);
}
public Proc3DOut eval_proc3d_dirt_road_ex(float3 p, float3 N, float3 d, float seed, float scale, float strength, float fp) {
    return eval_proc3d_layer(17u, p, N, d, seed, scale, strength, fp);
}

// 6 & 7. Unified R02 Dry Crater (alpine=false) & Alpine Snow Rock (alpine=true) in 3D.
static Proc3DOut eval_proc3d_rock_biome(bool alpine, float3 p, float3 N, float seed, float scale, float strength, float fp,
                                        float3 ctx_params = float3(0.0f)) {
    uint s0 = uint(int(floor(seed * 131.0f))) ^ (alpine ? 0x9F14D36Bu : 0x7C2E85B1u);
    float sc = max(scale, 1e-3f), fp_sc = max(fp, 0.0f) * sc, fvar = 0.0f;
    SurfaceContext ctx = make_surface_context(p, N, ctx_params);
    float3 ps = p * sc;
    float3 pw = domain_warp_3d(ps, alpine ? 0.22f : 0.18f, alpine ? 2.1f : 1.8f, alpine ? 0.065f : 0.055f, alpine ? 6.8f : 5.8f, s0);
    float4 macro = fbm_3d_core(pw * (alpine ? 2.8f : 2.2f), 3u, 2.06f, alpine ? 0.54f : 0.53f, s0 + (alpine ? 23u : 19u), false, alpine ? 2.8f : 2.2f, fp_sc, fvar);
    float4 ridge = fbm_3d_core(pw * (alpine ? 6.2f : 5.8f), 4u, alpine ? 2.14f : 2.12f, alpine ? 0.54f : 0.52f, s0 + (alpine ? 79u : 67u), true, alpine ? 6.2f : 5.8f, fp_sc, fvar);
    float3 vp = alpine ? float3(pw.x * 3.6f, pw.y * 3.6f, dot(pw, ctx.strata_dir) * 9.0f) : (ps * 22.0f + pw * 0.45f);
    Voronoi3D v = voronoi_3d_f2_f1(vp, alpine ? 0.92f : 0.94f, s0 + (alpine ? 131u : 163u));
    float aa = band_weight(alpine ? 185.0f : 160.0f, fp_sc);
    fvar += (1.0f - aa) * 0.18f;
    float4 gr = aa > 1e-4f ? value_noise_3d(ps * (alpine ? 185.0f : 160.0f), s0 + (alpine ? 241u : 229u)) : float4(0.5f, 0.0f, 0.0f, 0.0f);
    if (!alpine) {
        float z_bed = dot(pw, ctx.strata_dir);
        float bed = smoothstep(-0.75f, 0.75f, sin((z_bed * 7.2f + macro.x * 2.4f + v.f2_f1 * 0.35f) * 6.2831853f));
        float crack = smoothstep(0.68f, 0.94f, 1.0f - ridge.x) * smoothstep(0.28f, 0.72f, macro.x);
        float shard = smoothstep(0.04f, 0.14f, v.f2_f1) * smoothstep(0.46f, 0.16f, v.f1) * smoothstep(0.42f, 0.58f, v.cell_id);
        float crevice = saturate(crack * 0.72f + (1.0f - ridge.x) * 0.34f), ao = 1.0f - crevice * 0.48f;
        float rt = saturate(macro.x * 0.46f + ridge.x * 0.34f + bed * 0.20f);
        float3 col = ramp3(float3(0.092f, 0.084f, 0.072f), float3(0.185f, 0.170f, 0.146f), float3(0.295f, 0.274f, 0.238f), rt) * ao;
        col = lerp(col, lerp(float3(0.12f, 0.11f, 0.095f), float3(0.31f, 0.285f, 0.245f), frac(v.cell_id * 7.7f)), shard * 0.78f);
        col = lerp(col, float3(0.048f, 0.044f, 0.038f), crack * 0.42f);
        float dm = saturate(smoothstep(0.58f, 0.90f, N.z) * (0.45f + 0.45f * (1.0f - ridge.x)) + crevice * 0.50f * smoothstep(0.25f, 0.65f, N.z) - 0.24f);
        float dw = height_lerp(saturate(ridge.x * 0.75f + shard * 0.55f), saturate(macro.x * 0.65f + 0.25f), dm, 0.20f);
        col = lerp(col, float3(0.235f, 0.210f, 0.172f) * (0.88f + 0.24f * gr.x), dw * 0.82f);
        float3 g = ridge.yzw * 0.2088f + v.edge_grad * (shard * 0.60f) + gr.yzw * (160.0f * 0.0014f * aa);
        float rough = clamp(0.90f + 0.05f * dw + 0.03f * crevice - shard * 0.03f, 0.86f, 0.97f);
        apply_surface_context(ctx, col, rough, crevice, ridge.x, macro.x, gr.x, fvar);
        return mk_out(col, perturb_normal_3d(N, g, strength * lerp(1.0f, 0.62f, dw)), rough, ao);
    }
    float frost_n = value_noise_3d(ps * 46.0f, s0 + 313u).x;
    float crack = (1.0f - smoothstep(0.0f, 0.042f, v.f2_f1)) * smoothstep(0.40f, 0.78f, macro.x * 0.6f + ridge.x * 0.4f);
    float gully = smoothstep(0.34f, 0.84f, 1.0f - ridge.x);
    float crevice = saturate(gully * 0.76f + crack * 0.46f), ao = 1.0f - crevice * 0.52f;
    float rt = saturate(macro.x * 0.45f + ridge.x * 0.40f + smoothstep(0.04f, 0.24f, v.f2_f1) * 0.15f);
    float3 rock_c = ramp3(float3(0.028f, 0.032f, 0.040f), float3(0.068f, 0.075f, 0.088f), float3(0.128f, 0.138f, 0.156f), rt) * (0.88f + 0.24f * gr.x) * ao;
    float gr_edge = (frost_n - 0.5f) * 0.36f + (gr.x - 0.5f) * 0.24f;
    float s_raw = saturate(gully * 0.78f + crack * 0.52f + (1.0f - macro.x) * 0.22f - 0.14f) * smoothstep(0.28f, 0.66f, N.z)
                + smoothstep(0.62f, 0.88f, N.z) * saturate(gully * 0.58f + (1.0f - ridge.x) * 0.34f + macro.x * 0.24f - 0.26f);
    float frost_w = smoothstep(0.24f, 0.68f, s_raw + gr_edge) * 0.56f;
    float pack_w = smoothstep(0.50f, 0.84f, s_raw + gr_edge * 0.65f);
    float sw = saturate(max(frost_w, pack_w)) * smoothstep(0.26f, 0.44f, N.z);
    float3 snow_c = lerp(float3(0.56f, 0.64f, 0.76f), float3(0.84f, 0.88f, 0.93f), saturate(0.35f + 0.40f * frost_n + 0.35f * gr.x));
    float3 nr = perturb_normal_3d(N, ridge.yzw * 0.1984f + v.edge_grad * float3(3.6f, 3.6f, 9.0f) * (crack * 0.12f) + gr.yzw * (185.0f * 0.0014f * aa), strength);
    float3 ns = perturb_normal_3d(N, gr.yzw * (185.0f * 0.0009f * aa) + macro.yzw * 0.0392f, strength * 0.65f);
    float rough = lerp(clamp(0.90f + 0.05f * crevice + (gr.x - 0.5f) * 0.04f, 0.88f, 0.96f), clamp(0.85f + 0.06f * gr.x, 0.84f, 0.92f), sw);
    float3 col = lerp(rock_c, snow_c, sw);
    apply_surface_context(ctx, col, rough, crevice * (1.0f - sw), ridge.x, macro.x, gr.x, fvar);
    return mk_out(col, unit(lerp(nr, ns, sw)), rough, lerp(ao, 0.96f, sw));
}

public Proc3DOut eval_proc3d_dry_crater_ex(float3 p, float3 N, float seed, float scale, float strength, float fp) {
    return eval_proc3d_rock_biome(false, p, N, seed, scale, strength, fp);
}
public Proc3DOut eval_proc3d_alpine_snow_rock_ex(float3 p, float3 N, float seed, float scale, float strength, float fp) {
    return eval_proc3d_rock_biome(true, p, N, seed, scale, strength, fp);
}

// Unified dispatcher for proc3d shader kinds (13..19); single shared shell & base-layer call sites for compact MSL/SPIR-V.
public Proc3DOut eval_proc3d_layer(uint kind, float3 p, float3 N, float3 d, float seed, float scale, float strength, float fp,
                                   float3 ctx_params = float3(0.0f)) {
    if (kind == 18u || kind == 19u) return eval_proc3d_rock_biome(kind == 19u, p, N, seed, scale, strength, fp, ctx_params);
    Proc3DOut base = (kind == 14u || kind == 16u || kind == 17u)
        ? eval_proc3d_soil_gravel_ex(p, N, seed, scale, strength, fp, ctx_params)
        : eval_proc3d_granite_ex(p, N, seed, scale, strength, fp, ctx_params);
    if (kind <= 14u) return base;
    float sc = max(scale, 1e-3f), cov = 0.0f, sh = 0.03f, sf = 230.0f * sc, cf = 5.2f * sc, bnd = 1.0f, dm = 0.30f;
    float3 c0 = float3(0.0f), c1 = float3(0.0f), c2 = float3(0.0f), c3 = float3(0.0f);
    uint s_sh = 0u, s_base = uint(int(floor(seed * 131.0f)));
    if (kind == 15u) {
        float slope = smoothstep(0.62f, 0.84f, N.z);
        if (slope <= 0.001f) return base;
        uint s0 = s_base ^ 0x6B4A91F3u;
        float4 clump = fbm_3d_grad(p * (sc * 4.2f), 3u, 2.08f, 0.52f, s0 + 701u);
        float raw = slope * saturate(clump.x * 1.05f + saturate((1.0f - base.ao) * 1.8f) * 0.55f - 0.05f);
        cov = height_lerp(saturate((base.ao - 0.45f) * 1.45f), saturate(clump.x * 1.05f + 0.30f), raw, 0.20f) * slope;
        sh = 0.030f; sf = 420.0f * sc; cf = 12.0f * sc; bnd = 0.34f; dm = 0.26f; s_sh = s0 + 911u;
        c0 = float3(0.042f, 0.062f, 0.015f); c1 = float3(0.125f, 0.168f, 0.036f);
        c2 = float3(0.242f, 0.262f, 0.068f); c3 = float3(0.228f, 0.188f, 0.062f);
    } else if (kind == 16u) {
        float slope = smoothstep(0.45f, 0.72f, N.z);
        if (slope <= 0.001f) return base;
        uint s0 = s_base ^ 0x2E8F5B1Du;
        float3 pw = domain_warp_3d(p * sc, 0.28f, 1.3f, 0.09f, 3.8f, s0 + 801u);
        Voronoi3D cl = voronoi_3d_f2_f1(pw * 2.6f, 0.90f, s0 + 811u);
        float4 macro = fbm_3d_grad(pw * 1.15f, 3u, 2.05f, 0.54f, s0 + 853u);
        float tm = slope * saturate(macro.x * 1.25f + (1.0f - cl.f1) * 0.52f * smoothstep(0.08f, 0.30f, cl.cell_id) + 0.14f);
        cov = clamp(height_lerp(saturate(1.0f - base.ao + 0.10f), saturate(macro.x * 0.70f + 0.56f), tm, 0.22f), 0.22f, 0.96f) * slope;
        sh = 0.052f; sf = 260.0f * sc; cf = 5.2f * sc; bnd = 1.10f;
        dm = clamp(0.28f + 0.40f * smoothstep(0.30f, 0.76f, cl.cell_id), 0.24f, 0.68f); s_sh = s0 + 977u;
        c0 = float3(0.044f, 0.074f, 0.016f); c1 = float3(0.128f, 0.186f, 0.036f);
        c2 = float3(0.248f, 0.268f, 0.064f); c3 = float3(0.315f, 0.228f, 0.068f);
    } else {
        uint s0 = s_base ^ 0x4A93C1E7u;
        float3 ps = p * sc;
        float4 w_road = value_noise_3d(float3(ps.x * 0.65f, ps.y * 0.45f, ps.z * 0.65f), s0 + 11u);
        float4 w_edge = fbm_3d_grad(ps * 2.2f, 3u, 2.10f, 0.54f, s0 + 37u);
        float xc = ps.x + (w_road.x - 0.5f) * 0.38f, ax = abs(xc), dr = (ax - 0.56f) / 0.21f, rut = exp(-dr * dr);
        float crown = smoothstep(0.38f, 0.14f, ax), verge = smoothstep(0.84f, 1.32f, ax + (w_edge.x - 0.5f) * 0.42f);
        float4 drag = value_noise_3d(float3(xc * 18.0f, ps.y * 2.6f, ps.z * 8.0f), s0 + 67u);
        float grv = smoothstep(0.58f, 0.88f, base.ao) * saturate(1.0f - rut * 0.78f) * (1.0f - verge * 0.65f);
        float3 col = lerp(base.albedo, float3(0.245f, 0.195f, 0.132f) * (0.88f + 0.24f * w_edge.x), (1.0f - verge) * (0.62f - grv * 0.35f));
        col = lerp(col, float3(0.165f, 0.128f, 0.086f) * (0.90f + 0.20f * drag.x), rut * 0.58f);
        float3 rut_g = float3((xc >= 0.0f ? 1.0f : -1.0f) * (ax - 0.56f) * rut * 1.45f, 0.0f, 0.0f);
        base.albedo = max(col, float3(0.005f));
        base.normal = perturb_normal_3d(base.normal, rut_g + drag.yzw * (rut * 0.06f), strength);
        base.roughness = clamp(lerp(0.93f, 0.87f, rut) - grv * 0.02f + (w_edge.x - 0.5f) * 0.04f, 0.86f, 0.96f);
        float slope = smoothstep(0.50f, 0.76f, N.z);
        float gm = slope * saturate(max(crown * smoothstep(0.36f, 0.68f, w_edge.x) * 0.72f, verge));
        cov = height_lerp(saturate(grv * 0.8f + 0.25f), saturate(w_edge.x * 0.75f + 0.30f), gm, 0.22f) * slope;
        sh = 0.036f; sf = 220.0f * sc; cf = 5.5f * sc; bnd = 0.90f; dm = 0.44f; s_sh = s0 + 211u;
        c0 = float3(0.054f, 0.070f, 0.024f); c1 = float3(0.118f, 0.142f, 0.046f);
        c2 = float3(0.212f, 0.204f, 0.076f); c3 = float3(0.265f, 0.198f, 0.082f);
    }
    return eval_shell_groundcover(p, N, d, base.albedo, base.normal, base.roughness, cov, sh, sf, cf, bnd, c0, c1, c2, c3, dm, fp, s_sh);
}
