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
    return float3(
        float(h0 & 0x00FFFFFFu),
        float(h1 & 0x00FFFFFFu),
        float(h2 & 0x00FFFFFFu)
    ) * (1.0f / 16777216.0f);
}

// C2 quintic 3D value noise with exact analytical gradient: float4(value, dF/dx, dF/dy, dF/dz).
public float4 value_noise_3d(float3 p, uint seed) {
    float3 i = floor(p);
    float3 f = p - i;
    int3 ci = int3(int(i.x), int(i.y), int(i.z));
    float3 u = f * f * f * (f * (f * 6.0f - 15.0f) + 10.0f);
    float3 du = 30.0f * f * f * (f * (f - 2.0f) + 1.0f);

    float a = hash31(ci + int3(0, 0, 0), seed);
    float b = hash31(ci + int3(1, 0, 0), seed);
    float c = hash31(ci + int3(0, 1, 0), seed);
    float d = hash31(ci + int3(1, 1, 0), seed);
    float e = hash31(ci + int3(0, 0, 1), seed);
    float g = hash31(ci + int3(1, 0, 1), seed);
    float h = hash31(ci + int3(0, 1, 1), seed);
    float k = hash31(ci + int3(1, 1, 1), seed);

    float k0 = a;
    float k1 = b - a;
    float k2 = c - a;
    float k3 = e - a;
    float k4 = a - b - c + d;
    float k5 = a - c - e + h;
    float k6 = a - b - e + g;
    float k7 = -a + b + c - d + e - g - h + k;

    float val = k0 + k1 * u.x + k2 * u.y + k3 * u.z
              + k4 * u.x * u.y + k5 * u.y * u.z + k6 * u.z * u.x
              + k7 * u.x * u.y * u.z;
    float3 grad = du * float3(
        k1 + k4 * u.y + k6 * u.z + k7 * u.y * u.z,
        k2 + k5 * u.z + k4 * u.x + k7 * u.z * u.x,
        k3 + k6 * u.x + k5 * u.y + k7 * u.x * u.y
    );
    return float4(val, grad.x, grad.y, grad.z);
}

// Multi-octave 3D FBM (standard or ridged) with rotated octaves and exact analytical gradient.
static float4 fbm_3d_core(float3 p, uint octaves, float lacunarity, float gain, uint seed, bool ridged) {
    Mat3 R = proc_rot_m();
    Mat3 acc;
    acc.c0 = float3(1.0f, 0.0f, 0.0f);
    acc.c1 = float3(0.0f, 1.0f, 0.0f);
    acc.c2 = float3(0.0f, 0.0f, 1.0f);

    float val = 0.0f;
    float3 grad = float3(0.0f);
    float amp = 0.5f;
    float freq = 1.0f;
    float norm = 0.0f;
    float3 q = p;

    for (uint i = 0u; i < octaves; ++i) {
        float4 n = value_noise_3d(q, seed + i * 1013u);
        float nv = n.x;
        float dg = 1.0f;
        if (ridged) {
            float c = 2.0f * nv - 1.0f;
            float r = 1.0f - abs(c);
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
    float3 fl = floor(p);
    float3 fr = p - fl;
    int3 base = int3(int(fl.x), int(fl.y), int(fl.z));

    float d1 = 8.0f;
    float3 mr = float3(0.0f);
    int3 best_c = int3(0, 0, 0);

    for (int z = -1; z <= 1; ++z) {
        for (int y = -1; y <= 1; ++y) {
            for (int x = -1; x <= 1; ++x) {
                int3 g = int3(x, y, z);
                float3 o = hash3(base + g, seed) * jitter + (0.5f - 0.5f * jitter);
                float3 r = float3(float(x), float(y), float(z)) + o - fr;
                float d = dot(r, r);
                if (d < d1) {
                    d1 = d;
                    mr = r;
                    best_c = g;
                }
            }
        }
    }

    float edge = 8.0f;
    float3 egrad = float3(0.0f);
    for (int z = -1; z <= 1; ++z) {
        for (int y = -1; y <= 1; ++y) {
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
                    if (dist < edge) {
                        edge = dist;
                        egrad = -dir;
                    }
                }
            }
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
    float3 q1 = p * freq1;
    float3 p1 = p;
    for (uint c = 0u; c < 3u; ++c) {
        float fc = float(c);
        p1[c] += (value_noise_3d(q1 + float3(31.4f, 17.2f, 5.8f) * fc, seed + 11u + c * 18u).x - 0.5f) * amp1;
    }
    float3 q2 = p1 * freq2;
    float3 p2 = p1;
    for (uint c = 0u; c < 3u; ++c) {
        float fc = float(c);
        p2[c] += (value_noise_3d(q2 + float3(11.3f, 53.7f, 23.1f) * fc, seed + 61u + c * 18u).x - 0.5f) * amp2;
    }
    return p2;
}

// Reoriented Normal Mapping (tangent-space blend).
public float3 rnm_blend(float3 n1, float3 n2) {
    float3 t = n1 + float3(0.0f, 0.0f, 1.0f);
    float3 u = n2 * float3(-1.0f, -1.0f, 1.0f);
    return unit(t * dot(t, u) - u * t.z);
}

// Analytical 3D tangent-projected normal perturbation (preserves crisp 1-3mm dry rock edges).
public float3 perturb_normal_3d(float3 N, float3 grad, float strength) {
    float3 g_proj = grad - N * dot(grad, N);
    float3 delta = g_proj * strength;
    float len = length(delta);
    if (len > 0.68f) delta *= (0.68f / len);
    return unit(N - delta);
}

// Stratified matte mineral granite in 3D object/world-space (Macro strata + Meso cleavage + Micro crystals).
public Proc3DOut eval_proc3d_granite_ex(float3 p, float3 N, float seed, float scale, float strength, float fp) {
    uint s0 = uint(int(floor(seed * 131.0f))) ^ 0x51A7E31Du;
    float sc = max(scale, 1e-3f);
    float3 ps = p * sc;

    // 1. MACRO (0.3-1.2m): organic warped geological bedding planes + mineral tone variation.
    float3 pw = domain_warp_3d(ps, 0.16f, 1.9f, 0.048f, 6.2f, s0);
    float3 strata_dir = unit(float3(0.12f, -0.08f, 0.989f));
    float z_bed = dot(pw, strata_dir);

    float4 macro_fbm = fbm_3d_grad(pw * 2.4f, 3u, 2.05f, 0.52f, s0 + 19u);
    float4 strata_n = fbm_3d_grad(float3(pw.x * 1.8f, pw.y * 1.8f, z_bed * 8.5f), 3u, 2.05f, 0.55f, s0 + 43u);
    // Irregular broken horizontal bedding seams (modulated so they never look like painted stripes).
    float bed_val = sin((z_bed * 9.0f + macro_fbm.x * 2.8f) * 6.2831853f);
    float bed_ledge = smoothstep(-0.75f, 0.75f, bed_val);
    float bed_seam = smoothstep(0.76f, 0.96f, abs(strata_n.x * 2.0f - 1.0f)) * smoothstep(0.35f, 0.75f, macro_fbm.x);
    float3 strata_grad = strata_n.yzw * float3(1.8f, 1.8f, 8.5f) * 0.042f;

    // 2. MESO (0.05-0.25m): chiseled ridged rock relief + sparse heavily-warped cleavage fractures.
    float4 ridge_m = fbm_3d_core(pw * 6.5f, 4u, 2.12f, 0.52f, s0 + 211u, true);

    // Strongly warped Voronoi coordinates + stress mask so fractures are jagged, sparse, never a polygon net.
    float3 f_warp = domain_warp_3d(pw, 0.12f, 5.5f, 0.032f, 15.0f, s0 + 89u);
    float3 v_pos = float3(f_warp.x * 3.8f, f_warp.y * 3.8f, dot(f_warp, strata_dir) * 9.5f);
    Voronoi3D v1 = voronoi_3d_f2_f1(v_pos, 0.92f, s0 + 71u);
    float stress = smoothstep(0.45f, 0.75f, macro_fbm.x * 0.65f + ridge_m.x * 0.35f);
    float crack = (1.0f - smoothstep(0.0f, 0.040f, v1.f2_f1)) * stress;

    float crevice = saturate(crack * 0.68f + bed_seam * 0.45f + (1.0f - ridge_m.x) * 0.25f);
    float ao = 1.0f - crevice * 0.50f;

    // 3. MICRO (0.002-0.02m, infinite resolution): crisp granite crystal mosaic (quartz, feldspar, biotite).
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

    // Authentic mid-grey linear granite palette (#494742 dark, #6a6761 mid, #88857f light; zero butter/chalk).
    float3 c_dark    = float3(0.068f, 0.064f, 0.058f);
    float3 c_mid     = float3(0.145f, 0.138f, 0.126f);
    float3 c_lite    = float3(0.245f, 0.234f, 0.214f);
    float3 c_quartz  = float3(0.395f, 0.382f, 0.358f);
    float3 c_biotite = float3(0.024f, 0.022f, 0.020f);
    float3 c_crevice = float3(0.034f, 0.032f, 0.029f);

    float macro_t = saturate(macro_fbm.x * 0.48f + ridge_m.x * 0.34f + bed_ledge * 0.18f);
    float3 col = macro_t < 0.5f
        ? lerp(c_dark, c_mid, macro_t * 2.0f)
        : lerp(c_mid, c_lite, (macro_t - 0.5f) * 2.0f);

    // Subtle cool/warm mineral band shift (iron-trace vs cool feldspar).
    float3 tint = lerp(float3(0.95f, 0.97f, 1.02f), float3(1.04f, 1.00f, 0.95f), bed_ledge);
    col *= tint * (1.0f + speck * 0.65f);
    col = lerp(col, c_quartz, quartz * 0.52f);
    col = lerp(col, c_biotite, biotite * 0.58f);
    col = lerp(col * ao, c_crevice, crack * 0.46f + bed_seam * 0.26f);

    // Combine analytical gradients across strata, chiseled ridged rock, sparse fractures & micro crystals.
    float3 crack_g = v1.edge_grad * float3(3.8f, 3.8f, 9.5f) * (crack * 0.12f);
    float3 micro_g = g1.yzw * (72.0f * 0.0026f * aa1)
                   + g2.yzw * (195.0f * 0.0015f * aa2)
                   + g3.yzw * (480.0f * 0.00080f * aa3);

    float3 total_grad = strata_grad
                      + ridge_m.yzw * (6.5f * 0.028f)
                      + crack_g
                      + micro_g;

    float3 n_out = perturb_normal_3d(N, total_grad, strength);
    // 100% mineral matte roughness (0.84-0.96, zero plastic sheen).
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
