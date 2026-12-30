#pragma once
// =============================================================================
// Bob Material Kit (F_v2 Express Material Library)
// License: MIT (clean-room implementation, zero external dependencies).
// Targets: Metal MSL/AIR (macOS), Vulkan SPIR-V, D3D12 HLSL SM 6.0 (Windows).
//
// Usage:
//   #include "material_kit.slang"
//   MaterialEvalOut evalMyMaterial(float2 uv01, MaterialEcoTraits eco) { ... }
// =============================================================================

static const float MK_PI  = 3.14159265358979323846f;
static const float MK_TAU = 6.28318530717958647692f;

// -----------------------------------------------------------------------------
// Standard Material Structs
// -----------------------------------------------------------------------------

struct MaterialEcoTraits {
    float wetness;    // [0, 1] surface moisture / rain / puddle wetness
    float wear;       // [0, 1] traffic / weather abrasion
    float moss_cover; // [0, 1] biological moss / lichen accumulation
    float dust;       // [0, 1] dry mineral dust / silt settlement
    float scale_m;    // physical tile span in meters (default 0.90 m)
    uint  seed;       // deterministic 32-bit PRNG seed
};

struct MaterialEvalOut {
    float  height_mm; // metric height in millimeters (e.g. -15.0 .. +15.0 mm)
    float3 albedo;    // linear RGB reflectance [0, 1]
    float  roughness; // GGX perceptual roughness [0.04, 1.0]
    float  metallic;  // conductor mask [0.0, 1.0]
    float  ao;        // micro ambient occlusion [0.0, 1.0]
    float  cavity;    // crevice / mortar / valley mask [0.0, 1.0]
    float  porosity;  // surface porosity [0.0, 1.0] for physical wetting
};

MaterialEcoTraits mk_default_eco_traits(uint seed) {
    MaterialEcoTraits e;
    e.wetness    = 0.0f;
    e.wear       = 0.25f;
    e.moss_cover = 0.0f;
    e.dust       = 0.15f;
    e.scale_m    = 0.90f;
    e.seed       = seed;
    return e;
}

MaterialEvalOut mk_zero_eval_out() {
    MaterialEvalOut m;
    m.height_mm = 0.0f;
    m.albedo    = float3(0.35f, 0.35f, 0.35f);
    m.roughness = 0.75f;
    m.metallic  = 0.0f;
    m.ao        = 1.0f;
    m.cavity    = 0.0f;
    m.porosity  = 0.5f;
    return m;
}

// -----------------------------------------------------------------------------
// Deterministic PCG Hashes (2D & 3D) and Periodic Integer Wrapping
// -----------------------------------------------------------------------------

uint mk_pcg(uint v) {
    uint s = v * 747796405u + 2891336453u;
    uint w = ((s >> ((s >> 28u) + 4u)) ^ s) * 277803737u;
    return (w >> 22u) ^ w;
}

uint3 mk_pcg3(uint3 v) {
    v = v * 1664525u + 1013904223u;
    v.x += v.y * v.z; v.y += v.z * v.x; v.z += v.x * v.y;
    v ^= (v >> 16u);
    v.x += v.y * v.z; v.y += v.z * v.x; v.z += v.x * v.y;
    return v;
}

int mk_wrap_i(int c, int period) {
    int p = max(period, 1);
    int m = c % p;
    return (m < 0) ? (m + p) : m;
}

int2 mk_wrap_i2(int2 c, int2 period) {
    return int2(mk_wrap_i(c.x, period.x), mk_wrap_i(c.y, period.y));
}

// Fast branchless periodic wrap for c in [-1, period] (0 integer modulo ops).
static int2 mk_wrap_step1_i2(int2 c, int2 per) {
    int2 w = select(c < int2(0, 0), c + per, select(c >= per, c - per, c));
    return select(per <= int2(1, 1), int2(0, 0), w);
}

float mk_hash21(int2 p, uint seed) {
    uint h = mk_pcg(asuint(p.x) ^ mk_pcg(asuint(p.y) ^ (seed * 0x9E3779B9u)));
    return float(h & 0x00FFFFFFu) * (1.0f / 16777216.0f);
}

float mk_hash31(int3 p, uint seed) {
    uint h = mk_pcg(asuint(p.x) ^ mk_pcg(asuint(p.y) ^ mk_pcg(asuint(p.z) ^ (seed * 0x9E3779B9u))));
    return float(h & 0x00FFFFFFu) * (1.0f / 16777216.0f);
}

float2 mk_hash22(int2 p, uint seed) {
    uint3 u = uint3(asuint(p.x), asuint(p.y), seed ^ 0x85EBCA6Bu);
    uint3 r = mk_pcg3(u);
    return float2(r.x & 0x00FFFFFFu, r.y & 0x00FFFFFFu) * (1.0f / 16777216.0f);
}

float2 mk_quintic2(float2 t) {
    return t * t * t * (t * (t * 6.0f - 15.0f) + 10.0f);
}

float2 mk_quintic2_deriv(float2 t) {
    return 30.0f * t * t * (t * (t - 2.0f) + 1.0f);
}

float2 mk_rot2(float2 v, float rad) {
    float s, c;
    sincos(rad, s, c);
    return float2(c * v.x - s * v.y, s * v.x + c * v.y);
}

// -----------------------------------------------------------------------------
// Exact-Periodic Tileable Noise, Analytic Gradient, FBM, Ridged & Domain Warp
// -----------------------------------------------------------------------------

float mk_vnoise_tile(float2 uv01, int2 period, uint seed) {
    int2 per = max(period, int2(1, 1));
    float2 q = frac(uv01) * float2(per);
    int2 i0 = clamp(int2(floor(q)), int2(0, 0), per - int2(1, 1));
    float2 f = q - float2(i0);
    float2 u = mk_quintic2(f);

    int2 i1 = select(i0 + int2(1, 1) >= per, int2(0, 0), i0 + int2(1, 1));
    uint sm = seed * 0x9E3779B9u;
    uint hy0 = mk_pcg(asuint(i0.y) ^ sm);
    uint hy1 = mk_pcg(asuint(i1.y) ^ sm);
    uint ux0 = asuint(i0.x), ux1 = asuint(i1.x);

    const float inv24 = 1.0f / 16777216.0f;
    float v00 = float(mk_pcg(ux0 ^ hy0) & 0x00FFFFFFu) * inv24;
    float v10 = float(mk_pcg(ux1 ^ hy0) & 0x00FFFFFFu) * inv24;
    float v01 = float(mk_pcg(ux0 ^ hy1) & 0x00FFFFFFu) * inv24;
    float v11 = float(mk_pcg(ux1 ^ hy1) & 0x00FFFFFFu) * inv24;
    return lerp(lerp(v00, v10, u.x), lerp(v01, v11, u.x), u.y);
}

// Single-pass tileable value noise + analytic UV gradient: float3(val, dval/du, dval/dv).
float3 mk_vnoise_tile_grad(float2 uv01, int2 period, uint seed) {
    int2 per = max(period, int2(1, 1));
    float2 fper = float2(per);
    float2 q = frac(uv01) * fper;
    int2 i0 = clamp(int2(floor(q)), int2(0, 0), per - int2(1, 1));
    float2 f = q - float2(i0);
    float2 u  = mk_quintic2(f);
    float2 du = mk_quintic2_deriv(f);

    int2 i1 = select(i0 + int2(1, 1) >= per, int2(0, 0), i0 + int2(1, 1));
    uint sm = seed * 0x9E3779B9u;
    uint hy0 = mk_pcg(asuint(i0.y) ^ sm);
    uint hy1 = mk_pcg(asuint(i1.y) ^ sm);
    uint ux0 = asuint(i0.x), ux1 = asuint(i1.x);

    const float inv24 = 1.0f / 16777216.0f;
    float v00 = float(mk_pcg(ux0 ^ hy0) & 0x00FFFFFFu) * inv24;
    float v10 = float(mk_pcg(ux1 ^ hy0) & 0x00FFFFFFu) * inv24;
    float v01 = float(mk_pcg(ux0 ^ hy1) & 0x00FFFFFFu) * inv24;
    float v11 = float(mk_pcg(ux1 ^ hy1) & 0x00FFFFFFu) * inv24;

    float k1 = v10 - v00;
    float k2 = v01 - v00;
    float k3 = v00 - v10 - v01 + v11;
    float val = v00 + k1 * u.x + k2 * u.y + k3 * u.x * u.y;
    float2 grad = du * float2(k1 + k3 * u.y, k2 + k3 * u.x) * fper;
    return float3(val, grad);
}

float mk_fbm_tile(float2 uv01, int2 base_period, int octaves, float gain, uint seed) {
    int oct = clamp(octaves, 1, 8);
    int2 per = max(base_period, int2(1, 1));
    float amp = 1.0f;
    float sum = 0.0f;
    float norm = 0.0f;
    for (int i = 0; i < oct; ++i) {
        sum  += amp * mk_vnoise_tile(uv01, per, seed + uint(i) * 53u);
        norm += amp;
        per  *= 2;
        amp  *= gain;
    }
    return sum / max(norm, 1e-6f);
}

float mk_ridged_tile(float2 uv01, int2 base_period, int octaves, float gain, uint seed) {
    int oct = clamp(octaves, 1, 8);
    int2 per = max(base_period, int2(1, 1));
    float amp = 1.0f;
    float w   = 1.0f;
    float sum = 0.0f;
    float norm = 0.0f;
    for (int i = 0; i < oct; ++i) {
        float n = mk_vnoise_tile(uv01, per, seed + uint(i) * 71u) * 2.0f - 1.0f;
        float r = saturate(1.0f - abs(n));
        r = r * r * w;
        w = clamp(r * 1.85f, 0.15f, 1.0f);
        sum  += amp * r;
        norm += amp;
        per  *= 2;
        amp  *= gain;
    }
    return saturate(sum / max(norm, 1e-6f));
}

float2 mk_domain_warp_tile(float2 uv01, int2 base_period, float amp, uint seed) {
    float wx = mk_fbm_tile(uv01, base_period, 3, 0.5f, seed + 19u) * 2.0f - 1.0f;
    float wy = mk_fbm_tile(uv01 + float2(0.37f, 0.61f), base_period, 3, 0.5f, seed + 97u) * 2.0f - 1.0f;
    return frac(uv01 + float2(wx, wy) * amp);
}

// -----------------------------------------------------------------------------
// Tileable Voronoi (F1/F2/Edge/CellID) — for stone, masonry, cracked rock
// -----------------------------------------------------------------------------

struct MkVoronoiResult {
    float  f1;        // distance to nearest cell center
    float  f2;        // distance to second-nearest cell center
    float  edge_dist; // F2 - F1 (0 at cell border)
    float2 cell_id;   // deterministic [0, 1)^2 ID of nearest cell
    float2 delta;     // vector from nearest cell center to sample point
};

MkVoronoiResult mk_voronoi_tile(float2 uv01, int2 period, float jitter, uint seed) {
    int2 per = max(period, int2(1, 1));
    float jit = saturate(jitter);
    float2 q = frac(uv01) * float2(per);
    int2 base = clamp(int2(floor(q)), int2(0, 0), per - int2(1, 1));
    float2 f = q - float2(base);

    float d1 = 1e9f, d2 = 1e9f;
    float2 best_id = float2(0.5f, 0.5f);
    float2 best_delta = float2(0.0f, 0.0f);

    for (int dy = -1; dy <= 1; ++dy) {
        for (int dx = -1; dx <= 1; ++dx) {
            int2 cell = mk_wrap_step1_i2(base + int2(dx, dy), per);
            float2 rnd = mk_hash22(cell, seed);
            float2 pt = float2(float(dx), float(dy)) + lerp(float2(0.5f, 0.5f), rnd, jit);
            float2 diff = f - pt;
            float d = dot(diff, diff);
            if (d < d1) {
                d2 = d1;
                d1 = d;
                best_id = rnd;
                best_delta = diff;
            } else if (d < d2) {
                d2 = d;
            }
        }
    }

    MkVoronoiResult res;
    res.f1        = sqrt(max(d1, 0.0f));
    res.f2        = sqrt(max(d2, 0.0f));
    res.edge_dist = max(res.f2 - res.f1, 0.0f);
    res.cell_id   = best_id;
    res.delta     = best_delta;
    return res;
}

// -----------------------------------------------------------------------------
// Organic Continuous Cushion Mounds (ZERO Voronoi polygonal cracks!)
// Ideal for moss cushions, snow drifts, soft soil mounds, and biological turf.
// Uses smooth additive Gaussian/metaball kernel blending + periodic domain warp
// so overlapping domes merge organically without dark polygonal seam networks.
// -----------------------------------------------------------------------------

struct MkCushionResult {
    float height;    // [0, 1] smooth continuous organic mound elevation
    float dome_mask; // [0, 1] crown highlight mask (1 at mound tops)
    float valley_ao; // [0, 1] soft organic hollow darkening (no sharp cracks)
    float tuft_var;  // [0, 1] per-patch organic variation
};

static float mk_gaussian_mound_layer(float2 uv01, int2 period, uint seed, out float out_var) {
    int2 per = max(period, int2(1, 1));
    float2 q = frac(uv01) * float2(per);
    int2 base = clamp(int2(floor(q)), int2(0, 0), per - int2(1, 1));
    float2 f = q - float2(base);

    float h_acc = 0.0f;
    float w_acc = 0.0f;
    float v_acc = 0.0f;

    for (int dy = -1; dy <= 1; ++dy) {
        for (int dx = -1; dx <= 1; ++dx) {
            int2 cell = mk_wrap_step1_i2(base + int2(dx, dy), per);
            float2 rnd = mk_hash22(cell, seed);
            float  rnd_h = mk_hash21(cell, seed + 131u);
            float2 center = float2(float(dx), float(dy)) + lerp(float2(0.18f, 0.18f), float2(0.82f, 0.82f), rnd);
            float2 diff = f - center;
            // Mild organic anisotropy per mound
            float ang = rnd.x * MK_TAU;
            float2 loc = mk_rot2(diff, ang);
            float inv_sx = rcp(max(lerp(0.82f, 1.25f, rnd.y), 1e-4f));
            loc.x *= inv_sx;

            float r2 = dot(loc, loc);
            float sigma2 = lerp(0.24f, 0.48f, rnd_h);
            float g = exp2(-r2 * (1.44269504f / max(sigma2, 1e-4f)));
            float amp = lerp(0.55f, 1.0f, rnd_h);

            h_acc += g * amp;
            w_acc += g;
            v_acc += g * rnd.x;
        }
    }

    out_var = (w_acc > 1e-5f) ? (v_acc / w_acc) : 0.5f;
    // Soft saturation prevents flat clipping while keeping smooth valleys
    return 1.0f - exp2(-h_acc * 1.6590993f);
}

MkCushionResult mk_cushion_mounds_tile(float2 uv01, int2 base_period, uint seed) {
    int2 per = max(base_period, int2(2, 2));
    // Periodic domain warp breaks any lattice regularity
    float2 uv_w1 = mk_domain_warp_tile(uv01, max(per / 2, int2(2, 2)), 0.085f, seed + 13u);
    float2 uv_w2 = mk_domain_warp_tile(uv01, per, 0.042f, seed + 47u);

    float var1 = 0.5f, var2 = 0.5f;
    float macro_mound = mk_gaussian_mound_layer(uv_w1, per, seed + 101u, var1);
    float meso_mound  = mk_gaussian_mound_layer(uv_w2, per * 2, seed + 211u, var2);
    float micro_tuft  = mk_fbm_tile(uv_w2, per * 4, 4, 0.52f, seed + 307u);

    float h = saturate(macro_mound * 0.58f + meso_mound * 0.28f + micro_tuft * 0.14f);

    MkCushionResult res;
    res.height    = h;
    res.dome_mask = smoothstep(0.42f, 0.86f, h);
    res.valley_ao = smoothstep(0.08f, 0.68f, h);
    res.tuft_var  = saturate(var1 * 0.65f + var2 * 0.35f);
    return res;
}

// -----------------------------------------------------------------------------
// Finite-Safety, Physical Porosity Wetting & PBR Clamps
// -----------------------------------------------------------------------------

float mk_finite_safe(float v, float fallback) {
    return (isnan(v) || isinf(v)) ? fallback : v;
}

float3 mk_finite_safe3(float3 v, float3 fallback) {
    return float3(
        mk_finite_safe(v.x, fallback.x),
        mk_finite_safe(v.y, fallback.y),
        mk_finite_safe(v.z, fallback.z)
    );
}

// Physically-based porous wetting: wet porous surfaces darken via internal
// scattering and become smoother (lower roughness) as water fills micro-pores.
void mk_apply_porosity(inout MaterialEvalOut m, float wetness) {
    float w = saturate(mk_finite_safe(wetness, 0.0f));
    float p = saturate(mk_finite_safe(m.porosity, 0.5f));
    float wet_eff = w * (0.30f + 0.70f * p);
    // Porous darkening (exponent 1.0 -> 1.85 on linear albedo, fast-math safe via exp2/log2)
    float3 darkened = exp2(log2(max(m.albedo, float3(1e-4f))) * (1.0f + 0.85f * wet_eff));
    m.albedo = lerp(m.albedo, darkened * lerp(1.0f, 0.58f, wet_eff), wet_eff);
    // Wet film reduces roughness smoothly without turning matte dirt into chrome
    float target_r = lerp(0.14f, 0.07f, w);
    m.roughness = lerp(m.roughness, min(m.roughness, target_r), w * (0.55f + 0.45f * (1.0f - p)));
}

MaterialEvalOut mk_clamp_pbr(MaterialEvalOut m) {
    MaterialEvalOut o;
    o.height_mm = clamp(mk_finite_safe(m.height_mm, 0.0f), -50.0f, 50.0f);
    o.albedo    = clamp(mk_finite_safe3(m.albedo, float3(0.25f, 0.25f, 0.25f)), float3(0.015f), float3(0.95f));
    o.roughness = clamp(mk_finite_safe(m.roughness, 0.75f), 0.04f, 0.99f);
    o.metallic  = clamp(mk_finite_safe(m.metallic, 0.0f), 0.0f, 1.0f);
    o.ao        = clamp(mk_finite_safe(m.ao, 1.0f), 0.0f, 1.0f);
    o.cavity    = clamp(mk_finite_safe(m.cavity, 0.0f), 0.0f, 1.0f);
    o.porosity  = clamp(mk_finite_safe(m.porosity, 0.5f), 0.0f, 1.0f);
    return o;
}

#ifdef MK_SELFTEST_ENTRY
[shader("compute")]
[numthreads(8, 8, 1)]
void cs_mk_selftest(
    uint3 tid : SV_DispatchThreadID,
    RWStructuredBuffer<float4> out_buf
) {
    float2 uv = (float2(tid.xy) + 0.5f) / 64.0f;
    MaterialEcoTraits eco = mk_default_eco_traits(42u);
    float2 uvw = mk_domain_warp_tile(uv, int2(4, 4), 0.05f, eco.seed);
    float f = mk_fbm_tile(uvw, int2(4, 4), 4, 0.5f, eco.seed);
    float r = mk_ridged_tile(uvw, int2(6, 6), 3, 0.5f, eco.seed + 7u);
    MkVoronoiResult v = mk_voronoi_tile(uv, int2(5, 5), 0.85f, eco.seed + 13u);
    MkCushionResult c = mk_cushion_mounds_tile(uv, int2(4, 4), eco.seed + 29u);
    float h3 = mk_hash31(int3(tid.x, tid.y, 1), eco.seed);

    MaterialEvalOut m = mk_zero_eval_out();
    m.height_mm = (f * 6.0f + r * 3.0f + c.height * 4.0f - 6.0f);
    m.albedo    = float3(0.25f + 0.15f * v.edge_dist, 0.22f + 0.12f * c.dome_mask, 0.18f + 0.05f * h3);
    m.roughness = lerp(0.85f, 0.55f, c.dome_mask);
    m.ao        = c.valley_ao;
    m.cavity    = 1.0f - c.valley_ao;
    m.porosity  = 0.65f;
    mk_apply_porosity(m, 0.25f);
    m = mk_clamp_pbr(m);

    uint idx = tid.y * 64u + tid.x;
    out_buf[idx] = float4(m.albedo, m.height_mm);
}
#endif
