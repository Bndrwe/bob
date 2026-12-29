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

static uint pcg_u32(uint v) {
    uint state = v * 747796405u + 2891336453u;
    uint word = ((state >> ((state >> 28u) + 4u)) ^ state) * 277803737u;
    return (word >> 22u) ^ word;
}

static Mat3 proc_rot_m() {
    Mat3 m;
    m.c0 = float3(0.0f, -0.8f, -0.6f);
    m.c1 = float3(0.8f, 0.36f, -0.48f);
    m.c2 = float3(0.6f, -0.48f, 0.64f);
    return m;
}

static Mat3 mat3_compose(Mat3 a, Mat3 b) {
    Mat3 o;
    o.c0 = mat3_mul(a, b.c0);
    o.c1 = mat3_mul(a, b.c1);
    o.c2 = mat3_mul(a, b.c2);
    return o;
}

public float hash31(int3 p, uint seed) {
    uint h = pcg_u32(uint(p.x) ^ pcg_u32(uint(p.y) ^ pcg_u32(uint(p.z) ^ seed)));
    return float(h & 0x00FFFFFFu) * (1.0f / 16777216.0f);
}

public float3 hash3(int3 p, uint seed) {
    uint h0 = pcg_u32(uint(p.x) ^ pcg_u32(uint(p.y) ^ pcg_u32(uint(p.z) ^ seed)));
    uint h1 = pcg_u32(h0 ^ 0x9E3779B9u);
    uint h2 = pcg_u32(h1 ^ 0x85EBCA6Bu);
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
    float k4 = a - b - c + d, k5 = a - c - e + h, k6 = a - b - e + g;
    float k7 = -a + b + c - d + e - g - h + k;
    float val = k0 + k1 * u.x + k2 * u.y + k3 * u.z + k4 * u.x * u.y + k5 * u.y * u.z + k6 * u.z * u.x + k7 * u.x * u.y * u.z;
    float3 grad = du * float3(
        k1 + k4 * u.y + k6 * u.z + k7 * u.y * u.z,
        k2 + k5 * u.z + k4 * u.x + k7 * u.z * u.x,
        k3 + k6 * u.x + k5 * u.y + k7 * u.x * u.y);
    return float4(val, grad.x, grad.y, grad.z);
}

// Multi-octave 3D FBM (standard or ridged) with rotated octaves and exact analytical gradient.
static float4 fbm_3d_core(float3 p, uint octaves, float lacunarity, float gain, uint seed, bool ridged) {
    Mat3 R = proc_rot_m(), acc;
    acc.c0 = float3(1.0f, 0.0f, 0.0f);
    acc.c1 = float3(0.0f, 1.0f, 0.0f);
    acc.c2 = float3(0.0f, 0.0f, 1.0f);
    float val = 0.0f, amp = 0.5f, freq = 1.0f, norm = 0.0f;
    float3 grad = float3(0.0f), q = p;
    for (uint i = 0u; i < octaves; ++i) {
        float4 n = value_noise_3d(q, seed + i * 1013u);
        float nv = n.x, dg = 1.0f;
        if (ridged) {
            float c = 2.0f * nv - 1.0f, r = 1.0f - abs(c);
            nv = r * r;
            dg = -4.0f * r * (c >= 0.0f ? 1.0f : -1.0f);
        }
        val += amp * nv;
        grad += (amp * freq * dg) * mat3_tmul(acc, n.yzw);
        norm += amp;
        q = mat3_mul(R, q) * lacunarity + float3(13.7f, 29.3f, 7.1f);
        acc = mat3_compose(R, acc);
        amp *= gain;
        freq *= lacunarity;
    }
    float inv = 1.0f / max(norm, 1e-6f);
    return float4(val * inv, grad.x * inv, grad.y * inv, grad.z * inv);
}

public float4 fbm_3d_grad(float3 p, uint octaves, float lacunarity, float gain, uint seed) {
    return fbm_3d_core(p, octaves, lacunarity, gain, seed, false);
}

// Exact Euclidean distance to Voronoi 3D bisector planes (sharp crystalline cleavage, zero bubbles).
public Voronoi3D voronoi_3d_f2_f1(float3 p, float jitter, uint seed) {
    float3 fl = floor(p), fr = p - fl;
    int3 base = int3(int(fl.x), int(fl.y), int(fl.z));
    float d1 = 8.0f;
    float3 mr = float3(0.0f);
    int3 best_c = int3(0, 0, 0);
    for (int z = -1; z <= 1; ++z)
        for (int y = -1; y <= 1; ++y)
            for (int x = -1; x <= 1; ++x) {
                int3 g = int3(x, y, z);
                float3 o = hash3(base + g, seed) * jitter + (0.5f - 0.5f * jitter);
                float3 r = float3(float(x), float(y), float(z)) + o - fr;
                float d = dot(r, r);
                if (d < d1) { d1 = d; mr = r; best_c = g; }
            }
    float edge = 8.0f;
    float3 egrad = float3(0.0f);
    for (int z = -1; z <= 1; ++z)
        for (int y = -1; y <= 1; ++y)
            for (int x = -1; x <= 1; ++x) {
                int3 g = int3(x, y, z);
                if (g.x == best_c.x && g.y == best_c.y && g.z == best_c.z) continue;
                float3 o = hash3(base + g, seed) * jitter + (0.5f - 0.5f * jitter);
                float3 r = float3(float(x), float(y), float(z)) + o - fr;
                float3 diff = r - mr;
                float len2 = dot(diff, diff);
                if (len2 > 1e-8f) {
                    float3 dir = diff * rsqrt(len2);
                    float dist = dot(0.5f * (mr + r), dir);
                    if (dist < edge) { edge = dist; egrad = -dir; }
                }
            }
    Voronoi3D out_v;
    out_v.f1 = sqrt(max(d1, 0.0f));
    out_v.f2_f1 = max(edge, 0.0f);
    out_v.cell_id = hash31(base + best_c, seed + 577u);
    out_v.edge_grad = egrad;
    return out_v;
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
    float3 t = n1 + float3(0.0f, 0.0f, 1.0f);
    float3 u = n2 * float3(-1.0f, -1.0f, 1.0f);
    return unit(t * dot(t, u) - u * t.z);
}

// Physical height-based layer blend (prevents muddy linear alpha transitions).
public float height_lerp(float h_a, float h_b, float mask, float contrast) {
    float ma = h_a + (1.0f - mask);
    float mb = h_b + mask;
    float mx = max(ma, mb) - max(contrast, 1e-3f);
    float wa = max(ma - mx, 0.0f);
    float wb = max(mb - mx, 0.0f);
    return wb / max(wa + wb, 1e-5f);
}

// Analytical 3D tangent-projected normal perturbation (preserves crisp 1-3mm dry rock edges).
public float3 perturb_normal_3d(float3 N, float3 grad, float strength) {
    float3 delta = (grad - N * dot(grad, N)) * strength;
    float len = length(delta);
    if (len > 0.68f) delta *= (0.68f / len);
    return unit(N - delta);
}

// 1. Stratified matte mineral granite in 3D (micro-fractured strata, dry cleavage, crystalline grain).
public Proc3DOut eval_proc3d_granite_ex(float3 p, float3 N, float seed, float scale, float strength, float fp) {
    uint s0 = uint(int(floor(seed * 131.0f))) ^ 0x51A7E31Du;
    float sc = max(scale, 1e-3f);
    float3 ps = p * sc;

    // Macro warped bedding + fine domain warp to eliminate artificial contour bands at 30cm closeup.
    float3 pw = domain_warp_3d(ps, 0.16f, 1.9f, 0.048f, 6.2f, s0);
    float4 micro_w = value_noise_3d(ps * 22.0f, s0 + 61u);
    float3 strata_dir = unit(float3(0.12f, -0.08f, 0.989f));
    float z_bed = dot(pw, strata_dir) + (micro_w.x - 0.5f) * 0.042f;

    float4 macro_fbm = fbm_3d_grad(pw * 2.4f, 3u, 2.05f, 0.52f, s0 + 19u);
    float4 strata_n = fbm_3d_grad(float3(pw.x * 1.8f, pw.y * 1.8f, z_bed * 7.2f), 3u, 2.05f, 0.55f, s0 + 43u);
    float4 ridge_m = fbm_3d_core(pw * 6.5f, 4u, 2.12f, 0.52f, s0 + 211u, true);

    // Warped Voronoi F2-F1 cleavage fractures (also breaks up strata contour edges).
    float3 f_warp = domain_warp_3d(pw, 0.12f, 5.5f, 0.032f, 15.0f, s0 + 89u);
    float3 v_pos = float3(f_warp.x * 3.8f, f_warp.y * 3.8f, dot(f_warp, strata_dir) * 9.5f);
    Voronoi3D v1 = voronoi_3d_f2_f1(v_pos, 0.92f, s0 + 71u);
    float stress = smoothstep(0.45f, 0.75f, macro_fbm.x * 0.65f + ridge_m.x * 0.35f);
    float crack = (1.0f - smoothstep(0.0f, 0.040f, v1.f2_f1)) * stress;

    float strata_brk = (v1.f2_f1 - 0.25f) * 0.55f + (micro_w.x - 0.5f) * 0.45f;
    float bed_val = sin((z_bed * 6.5f + macro_fbm.x * 2.6f + strata_brk) * 6.2831853f);
    float bed_ledge = smoothstep(-0.82f, 0.82f, bed_val);
    float bed_seam = smoothstep(0.78f, 0.96f, abs(strata_n.x * 2.0f - 1.0f))
                   * smoothstep(0.35f, 0.75f, macro_fbm.x)
                   * smoothstep(0.02f, 0.16f, v1.f2_f1);
    float3 strata_grad = strata_n.yzw * float3(1.8f, 1.8f, 6.2f) * 0.026f + micro_w.yzw * (22.0f * 0.0022f);

    float crevice = saturate(crack * 0.68f + bed_seam * 0.40f + (1.0f - ridge_m.x) * 0.25f);
    float ao = 1.0f - crevice * 0.50f;

    // Micro (0.002-0.02m, infinite resolution): crisp granite crystal mosaic (quartz, feldspar, biotite).
    float fp_sc = max(fp, 0.0f) * sc;
    float aa1 = saturate(1.25f - fp_sc * 95.0f);
    float aa2 = saturate(1.25f - fp_sc * 260.0f);
    float aa3 = saturate(1.25f - fp_sc * 640.0f);
    float4 g1 = value_noise_3d(ps * 72.0f, s0 + 307u);
    float4 g2 = value_noise_3d(ps * 195.0f, s0 + 409u);
    float4 g3 = value_noise_3d(ps * 480.0f, s0 + 521u);

    float speck = (g1.x - 0.5f) * 0.34f * aa1 + (g2.x - 0.5f) * 0.42f * aa2 + (g3.x - 0.5f) * 0.36f * aa3;
    float quartz = smoothstep(0.65f, 0.83f, g2.x * 0.45f + g3.x * 0.55f) * aa2;
    float biotite = smoothstep(0.67f, 0.85f, (1.0f - g2.x) * 0.45f + (1.0f - g3.x) * 0.55f) * aa2;

    float3 c_dark = float3(0.068f, 0.064f, 0.058f), c_mid = float3(0.145f, 0.138f, 0.126f);
    float3 c_lite = float3(0.245f, 0.234f, 0.214f), c_quartz = float3(0.395f, 0.382f, 0.358f);
    float3 c_biotite = float3(0.024f, 0.022f, 0.020f), c_crevice = float3(0.034f, 0.032f, 0.029f);

    float macro_t = saturate(macro_fbm.x * 0.48f + ridge_m.x * 0.34f + bed_ledge * 0.18f);
    float3 col = macro_t < 0.5f ? lerp(c_dark, c_mid, macro_t * 2.0f) : lerp(c_mid, c_lite, (macro_t - 0.5f) * 2.0f);
    float3 tint = lerp(float3(0.95f, 0.97f, 1.02f), float3(1.04f, 1.00f, 0.95f), bed_ledge);
    col *= tint * (1.0f + speck * 0.65f);
    col = lerp(col, c_quartz, quartz * 0.52f);
    col = lerp(col, c_biotite, biotite * 0.58f);
    col = lerp(col * ao, c_crevice, crack * 0.46f + bed_seam * 0.24f);

    float3 crack_g = v1.edge_grad * float3(3.8f, 3.8f, 9.5f) * (crack * 0.12f);
    float3 micro_g = g1.yzw * (72.0f * 0.0026f * aa1) + g2.yzw * (195.0f * 0.0015f * aa2) + g3.yzw * (480.0f * 0.00080f * aa3);
    float3 n_out = perturb_normal_3d(N, strata_grad + ridge_m.yzw * (6.5f * 0.028f) + crack_g + micro_g, strength);
    float rough = clamp(0.87f + 0.04f * (1.0f - quartz) + 0.05f * crevice + speck * 0.03f, 0.84f, 0.96f);

    Proc3DOut o;
    o.albedo = max(col, float3(0.006f));
    o.normal = n_out;
    o.roughness = rough;
    o.ao = ao;
    return o;
}

public Proc3DOut eval_proc3d_granite(float3 p, float3 N, float seed) {
    return eval_proc3d_granite_ex(p, N, seed, 1.0f, 0.85f, 0.0f);
}

// 2. Dry Earth & 3D Angular Gravel (0 PNG, infinite resolution, 2-scale 3D Voronoi pebbles + anti-tiling).
public Proc3DOut eval_proc3d_soil_gravel_ex(float3 p, float3 N, float seed, float scale, float strength, float fp) {
    uint s0 = uint(int(floor(seed * 131.0f))) ^ 0x3D71C9A5u;
    float sc = max(scale, 1e-3f);
    float3 ps = p * sc;
    float3 pw = domain_warp_3d(ps, 0.22f, 0.85f, 0.06f, 2.8f, s0);

    float4 m1 = fbm_3d_grad(pw * 0.85f, 3u, 2.07f, 0.52f, s0 + 17u);
    float4 m2 = fbm_3d_grad(pw * 3.6f, 3u, 2.11f, 0.54f, s0 + 53u);
    float fp_sc = max(fp, 0.0f) * sc;
    float aa1 = saturate(1.25f - fp_sc * 55.0f);
    float aa2 = saturate(1.25f - fp_sc * 220.0f);

    Voronoi3D v1 = voronoi_3d_f2_f1(ps * 22.0f + pw * 0.5f, 0.90f, s0 + 101u);
    float p1_pres = smoothstep(0.46f, 0.58f, v1.cell_id);
    float peb1 = smoothstep(0.05f, 0.16f, v1.f2_f1) * smoothstep(0.50f, 0.20f, v1.f1) * p1_pres;

    Voronoi3D v2 = voronoi_3d_f2_f1(ps * 68.0f, 0.92f, s0 + 173u);
    float p2_pres = smoothstep(0.38f, 0.52f, v2.cell_id);
    float peb2 = smoothstep(0.04f, 0.14f, v2.f2_f1) * smoothstep(0.50f, 0.18f, v2.f1) * p2_pres * aa1;

    float4 sand = value_noise_3d(ps * 210.0f, s0 + 257u);

    float3 c_humus = float3(0.055f, 0.043f, 0.030f);
    float3 c_earth = float3(0.132f, 0.102f, 0.068f);
    float3 c_dust  = float3(0.228f, 0.184f, 0.130f);
    float soil_t = saturate(m1.x * 0.58f + m2.x * 0.42f);
    float3 col = soil_t < 0.5f ? lerp(c_humus, c_earth, soil_t * 2.0f) : lerp(c_earth, c_dust, (soil_t - 0.5f) * 2.0f);
    col *= 1.0f + (sand.x - 0.5f) * 0.28f * aa2;

    float3 p1_col = lerp(float3(0.085f, 0.080f, 0.072f), float3(0.305f, 0.282f, 0.248f), frac(v1.cell_id * 7.31f));
    float3 p2_col = lerp(float3(0.105f, 0.098f, 0.088f), float3(0.325f, 0.302f, 0.268f), frac(v2.cell_id * 11.17f));
    col = lerp(col, p1_col, peb1 * 0.94f);
    col = lerp(col, p2_col, peb2 * (1.0f - peb1 * 0.7f) * 0.86f);

    float peb_rim = smoothstep(0.62f, 0.32f, v1.f1) * (1.0f - peb1) * p1_pres;
    float ao = saturate(1.0f - peb_rim * 0.44f - (1.0f - m2.x) * 0.18f);
    col *= ao;

    float3 total_grad = m1.yzw * (0.85f * 0.028f) + m2.yzw * (3.6f * 0.026f)
                      + v1.edge_grad * (peb1 * 0.65f) + v2.edge_grad * (peb2 * 0.38f)
                      + sand.yzw * (210.0f * 0.0016f * aa2);
    Proc3DOut o;
    o.albedo = max(col, float3(0.006f));
    o.normal = perturb_normal_3d(N, total_grad, strength);
    o.roughness = clamp(0.94f - peb1 * 0.08f - peb2 * 0.04f + (sand.x - 0.5f) * 0.04f, 0.84f, 0.98f);
    o.ao = saturate(ao * 0.65f + max(peb1, peb2 * 0.6f) * 0.35f);
    return o;
}

// 3. Raymarched Volumetric Shell Texturing (14 layers, 0 extra tris — Acerola / Jed Lengyel).
// Supports height tapering, h^2 droop curvature, deep Root AO lerp(0.16, 1.0, pow(h, 1.4)),
// Ground Color Blend at root, and warm Backlit SSS at tips.
public Proc3DOut eval_shell_groundcover(
    float3 p, float3 N, float3 d, float3 base_albedo, float3 base_normal, float base_rough,
    float cov, float shell_h, float strand_freq, float clump_freq, float bend,
    float3 col_root, float3 col_mid, float3 col_tip, float3 col_dry,
    float dry_mix, float fp, uint seed)
{
    Proc3DOut o;
    o.albedo = base_albedo;
    o.normal = base_normal;
    o.roughness = base_rough;
    o.ao = 1.0f;
    if (cov <= 0.02f) return o;

    float ndv = max(-dot(d, N), 0.18f);
    float3 step_t = (d - N * dot(d, N)) / ndv;
    float st_len = length(step_t);
    if (st_len > 1.85f) step_t *= (1.85f / st_len);

    // Distance AA fallback: blend smoothly to macro cover when pixel footprint exceeds strand spacing.
    float far_fade = saturate((fp * strand_freq - 0.65f) * 0.9f);
    if (far_fade >= 0.99f) {
        float3 avg_c = lerp(col_mid, col_dry, dry_mix * 0.45f) * lerp(0.52f, 0.94f, cov);
        o.albedo = lerp(base_albedo, avg_c, cov);
        o.normal = unit(lerp(base_normal, N, cov * 0.6f));
        o.roughness = lerp(base_rough, 0.90f, cov);
        return o;
    }

    float4 cn = value_noise_3d(p * clump_freq, seed + 29u);
    float2 bend_dir = float2(cn.x - 0.5f, cn.y - 0.5f) * (bend * shell_h);
    float4 wn = value_noise_3d(p * (clump_freq * 2.4f), seed + 41u);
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
        float2 bf = floor(uv - 0.5f);
        float best_d = 10.0f, best_id = 0.0f;
        float2 best_off = float2(0.0f);
        for (int oy = 0; oy <= 1; ++oy) {
            for (int ox = 0; ox <= 1; ++ox) {
                int2 c = int2(int(bf.x) + ox, int(bf.y) + oy);
                float3 rnd = hash3(int3(c.x, c.y, 0), seed + 7u);
                float2 ctr = float2(float(c.x), float(c.y)) + 0.10f + 0.80f * rnd.xy;
                float2 dl = uv - ctr;
                // Anisotropic thin blade cross-section (oriented per strand -> blades, never round beads).
                float ang = rnd.z * 6.2831853f;
                float ca = cos(ang), sa = sin(ang);
                float2 rot_d = float2(dl.x * ca + dl.y * sa, (-dl.x * sa + dl.y * ca) * 2.15f);
                float d2 = dot(rot_d, rot_d);
                if (d2 < best_d) { best_d = d2; best_id = rnd.z; best_off = dl; }
            }
        }
        float h_max = cov * (0.24f + 0.76f * best_id);
        float r_tip = (0.30f + 0.16f * frac(best_id * 13.7f)) * (1.0f - h * 0.84f);
        if (h <= h_max && best_d < r_tip * r_tip) {
            hit = true;
            hit_h = h;
            hit_id = best_id;
            hit_off = best_off / max(r_tip, 1e-3f);
            break;
        }
    }

    if (hit) {
        float root_ao = lerp(0.16f, 1.0f, pow(hit_h, 1.4f));
        float is_dry = smoothstep(1.0f - dry_mix, 1.0f, frac(hit_id * 5.31f));
        float3 fcol = hit_h < 0.5f ? lerp(col_root, col_mid, hit_h * 2.0f) : lerp(col_mid, col_tip, (hit_h - 0.5f) * 2.0f);
        fcol = lerp(fcol, col_dry, is_dry * (0.45f + 0.55f * hit_h));
        fcol = lerp(base_albedo * 0.85f, fcol, smoothstep(0.0f, 0.30f, hit_h));
        float sss = pow(hit_h, 1.8f) * (0.20f + 0.65f * saturate(1.0f - ndv));
        fcol = fcol * root_ao + col_tip * (sss * 0.28f);
        float3 sn = unit(N + float3(hit_off.x, hit_off.y, 0.0f) * 0.42f);
        float sr = lerp(0.92f, 0.78f, hit_h * 0.6f);
        if (far_fade > 0.0f) {
            float3 avg_c = lerp(col_mid, col_dry, dry_mix * 0.45f) * lerp(0.52f, 0.94f, cov);
            fcol = lerp(fcol, lerp(base_albedo, avg_c, cov), far_fade);
            sn = unit(lerp(sn, N, far_fade));
        }
        o.albedo = max(fcol, float3(0.005f));
        o.normal = sn;
        o.roughness = sr;
        o.ao = root_ao;
    } else {
        float sub_ao = lerp(1.0f, 0.46f, cov);
        o.albedo = base_albedo * sub_ao;
        o.ao = sub_ao;
    }
    return o;
}

// 4a. Volumetric Dry Moss on Stratified Granite (height_lerp + Z-up slope > 0.62 + cavity; ZERO vertical moss).
public Proc3DOut eval_proc3d_granite_moss_ex(float3 p, float3 N, float3 d, float seed, float scale, float strength, float fp) {
    Proc3DOut rock = eval_proc3d_granite_ex(p, N, seed, scale, strength, fp);
    float slope = smoothstep(0.62f, 0.84f, N.z);
    if (slope <= 0.001f) return rock;

    uint s0 = uint(int(floor(seed * 131.0f))) ^ 0x6B4A91F3u;
    float sc = max(scale, 1e-3f);
    float4 clump = fbm_3d_grad(p * (sc * 4.2f), 3u, 2.08f, 0.52f, s0 + 701u);
    float cavity = saturate((1.0f - rock.ao) * 1.8f);
    float raw_mask = slope * saturate(clump.x * 1.05f + cavity * 0.55f - 0.05f);
    float rock_h = saturate((rock.ao - 0.45f) * 1.45f);
    float moss_h = saturate(clump.x * 0.95f + 0.22f);
    float cov = height_lerp(rock_h, moss_h, raw_mask, 0.22f) * slope;

    return eval_shell_groundcover(
        p, N, d, rock.albedo, rock.normal, rock.roughness,
        cov, 0.012f, 175.0f * sc, 9.5f * sc, 0.28f,
        float3(0.038f, 0.044f, 0.020f),
        float3(0.095f, 0.110f, 0.042f),
        float3(0.175f, 0.168f, 0.082f),
        float3(0.165f, 0.135f, 0.068f),
        0.30f, fp, s0 + 911u);
}

// 4b. Low Meadow Turf & Dry Straw over 3D Soil/Gravel (Warped FBM + Voronoi clumping + Shell + Root Blend).
public Proc3DOut eval_proc3d_meadow_turf_ex(float3 p, float3 N, float3 d, float seed, float scale, float strength, float fp) {
    Proc3DOut soil = eval_proc3d_soil_gravel_ex(p, N, seed, scale, strength, fp);
    float slope = smoothstep(0.45f, 0.72f, N.z);
    if (slope <= 0.001f) return soil;

    uint s0 = uint(int(floor(seed * 131.0f))) ^ 0x2E8F5B1Du;
    float sc = max(scale, 1e-3f);
    float3 ps = p * sc;
    float3 pw = domain_warp_3d(ps, 0.28f, 1.3f, 0.09f, 3.8f, s0 + 801u);
    Voronoi3D cl = voronoi_3d_f2_f1(pw * 2.6f, 0.90f, s0 + 811u);
    float4 macro = fbm_3d_grad(pw * 1.15f, 3u, 2.05f, 0.54f, s0 + 853u);
    float turf_mask = slope * saturate(macro.x * 1.15f + (1.0f - cl.f1) * 0.38f - 0.18f);
    float cov = height_lerp(saturate(1.0f - soil.ao + 0.25f), saturate(macro.x * 0.7f + 0.35f), turf_mask, 0.24f) * slope;

    return eval_shell_groundcover(
        p, N, d, soil.albedo, soil.normal, soil.roughness,
        cov, 0.032f, 92.0f * sc, 4.5f * sc, 0.95f,
        float3(0.058f, 0.078f, 0.028f),
        float3(0.122f, 0.145f, 0.054f),
        float3(0.205f, 0.195f, 0.092f),
        float3(0.228f, 0.175f, 0.080f),
        0.38f, fp, s0 + 977u);
}

// Unified dispatcher for proc3d shader kinds (13=granite, 14=soil_gravel, 15=granite_moss, 16=meadow_turf).
public Proc3DOut eval_proc3d_layer(uint kind, float3 p, float3 N, float3 d, float seed, float scale, float strength, float fp) {
    if (kind == 14u) return eval_proc3d_soil_gravel_ex(p, N, seed, scale, strength, fp);
    if (kind == 15u) return eval_proc3d_granite_moss_ex(p, N, d, seed, scale, strength, fp);
    if (kind == 16u) return eval_proc3d_meadow_turf_ex(p, N, d, seed, scale, strength, fp);
    return eval_proc3d_granite_ex(p, N, seed, scale, strength, fp);
}
