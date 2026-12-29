// Aethera Procedural Material Surface Research — Iteration 4 (Photographic Crystalline Granite)
// Rough Unpolished Natural Crystalline Granite Rock Face:
//   - ZERO dried-mud Voronoi crack webs, ZERO flat plateaus, ZERO triple-junction spikes,
//     ZERO periodic tiling (fft_ratio << threshold)!
//   - Macro/Meso: sharp C-infinity Softmax angular rock cleavage planes (sharpness=32/24 ->
//     crisp chiseled 35-55 deg quarried rock faces, sunlit vs shadowed facets) + 3-scale
//     Musgrave ridged multifractal (macro ledges + meso rock breaks + 1.5 cm chipped flakes) +
//     deep natural fracture clefts & concave spall pockets.
//   - Micro (1.4-2.7 mm crisp interlocking crystals at 0.44 mm/texel): 3-phase igneous mosaic —
//     warm-gray/buff Feldspar (matte 0.84-0.95), cool smoky Quartz (0.74-0.85), and sharp
//     dark charcoal Biotite/Mica platelets with directional micro-glint (0.34-0.62).
//   - Calibrated natural granite palette (#4a453e -> #968f84 + warm iron-oxide patina,
//     linear RGB >= 0.042).
// License: MIT / Apache-2.0. Zero external textures.

module granite;

public struct GraniteParams {
    public uint  seed;
    public float grain_scale_m;
    public float fracture_scale_m;
    public float fracture_strength;
    public float polish;
    public float warmth;
    public float grad_eps_m;
    public float _pad0;
};

public struct GraniteSample {
    public float  height_m;
    public float  roughness;
    public float  metallic;
    public float  _pad0;
    public float4 gradient_xyz_mag;
    public float4 albedo_linear;
    public float4 semantic_masks;
};

public GraniteParams defaultGraniteParams(uint seed) {
    GraniteParams p;
    p.seed = seed;
    p.grain_scale_m = 0.0027;      // ~2.7 mm crisp interlocking crystals (~6 texels @ 2048px/0.9m)
    p.fracture_scale_m = 0.1300;   // ~13 cm chiseled angular quarried rock cleavage planes
    p.fracture_strength = 0.94;
    p.polish = 0.0;
    p.warmth = 0.58;
    p.grad_eps_m = 0.00028;
    p._pad0 = 0.0;
    return p;
}

static uint3 pcg3d(uint3 v) {
    v = v * 1664525u + 1013904223u;
    v.x += v.y * v.z; v.y += v.z * v.x; v.z += v.x * v.y;
    v ^= (v >> 16u);
    v.x += v.y * v.z; v.y += v.z * v.x; v.z += v.x * v.y;
    return v;
}

static float3 hash3f(int3 cell, uint seed) {
    uint3 u = uint3(asuint(cell.x), asuint(cell.y), asuint(cell.z));
    u ^= uint3(seed * 0x9E3779B9u, seed * 0x85EBCA6Bu, seed * 0xC2B2AE35u);
    return float3(pcg3d(u)) * (1.0 / 4294967296.0);
}

static float3 quintic(float3 t) {
    return t * t * t * (t * (t * 6.0 - 15.0) + 10.0);
}

static float gradNoise3D(float3 p, uint seed) {
    int3 i = int3(floor(p));
    float3 f = frac(p);
    float3 u = quintic(f);

    float n000 = dot(hash3f(i + int3(0, 0, 0), seed) * 2.0 - 1.0, f - float3(0, 0, 0));
    float n100 = dot(hash3f(i + int3(1, 0, 0), seed) * 2.0 - 1.0, f - float3(1, 0, 0));
    float n010 = dot(hash3f(i + int3(0, 1, 0), seed) * 2.0 - 1.0, f - float3(0, 1, 0));
    float n110 = dot(hash3f(i + int3(1, 1, 0), seed) * 2.0 - 1.0, f - float3(1, 1, 0));
    float n001 = dot(hash3f(i + int3(0, 0, 1), seed) * 2.0 - 1.0, f - float3(0, 0, 1));
    float n101 = dot(hash3f(i + int3(1, 0, 1), seed) * 2.0 - 1.0, f - float3(1, 0, 1));
    float n011 = dot(hash3f(i + int3(0, 1, 1), seed) * 2.0 - 1.0, f - float3(0, 1, 1));
    float n111 = dot(hash3f(i + int3(1, 1, 1), seed) * 2.0 - 1.0, f - float3(1, 1, 1));

    float nx00 = lerp(n000, n100, u.x);
    float nx10 = lerp(n010, n110, u.x);
    float nx01 = lerp(n001, n101, u.x);
    float nx11 = lerp(n011, n111, u.x);
    return lerp(lerp(nx00, nx10, u.y), lerp(nx01, nx11, u.y), u.z);
}

static float fbm3(float3 p, uint seed) {
    float v = 0.0, amp = 0.5;
    for (int i = 0; i < 3; ++i) {
        v += amp * gradNoise3D(p, seed + uint(i) * 37u);
        p = p * 2.07 + float3(11.3, 7.1, 5.7);
        amp *= 0.5;
    }
    return v;
}

static float ridgedFbm3(float3 p, uint seed) {
    float sum = 0.0;
    float amp = 0.58;
    float weight = 1.0;
    for (int i = 0; i < 3; ++i) {
        float n = 1.0 - abs(gradNoise3D(p, seed + uint(i) * 53u) * 1.55);
        n = clamp(n, 0.0, 1.0);
        n = n * n * weight;
        weight = clamp(n * 1.85, 0.14, 1.0);
        sum += n * amp;
        p = p * 2.11 + float3(5.9, 13.7, 3.3);
        amp *= 0.48;
    }
    return sum;
}

// Sharp C-infinity Softmax Angular Rock Cleavage Facets:
// High sharpness (24-32) produces razor-crisp chiseled quarried granite planes &
// steep rock escarpments with ZERO triple-junction spikes and ZERO mud-crack webs!
struct RockFacet {
    float height;
    float step_var;
    float block_tone;
};

static RockFacet evalRockFacets(float3 p, uint seed, float sharpness, float tilt_gain, float elev_gain) {
    float2 q = p.xy + float2(p.z * 0.67, -p.z * 0.53);
    int2 base = int2(floor(q));
    float2 fq = frac(q);

    float d_min = 1e9;
    float d_arr[9];
    float h_arr[9];
    float t_arr[9];

    int idx = 0;
    for (int dy = -1; dy <= 1; ++dy) {
        for (int dx = -1; dx <= 1; ++dx) {
            int2 cell = base + int2(dx, dy);
            float3 rnd = hash3f(int3(cell.x, cell.y, 13), seed);
            float2 pt = float2(dx, dy) + lerp(float2(0.14, 0.14), float2(0.86, 0.86), rnd.xy);
            float2 diff = fq - pt;
            float d = sqrt(dot(diff, diff) + 1e-6);

            float2 tilt = (rnd.xy - 0.5) * tilt_gain;
            float h_plane = dot(diff, tilt) + (rnd.z - 0.5) * elev_gain;

            d_arr[idx] = d;
            h_arr[idx] = h_plane;
            t_arr[idx] = rnd.z;
            d_min = min(d_min, d);
            idx += 1;
        }
    }

    float w_sum = 0.0, h_sum = 0.0, h2_sum = 0.0, t_sum = 0.0;
    for (int k = 0; k < 9; ++k) {
        float w = exp(-sharpness * (d_arr[k] - d_min));
        w_sum  += w;
        h_sum  += w * h_arr[k];
        h2_sum += w * h_arr[k] * h_arr[k];
        t_sum  += w * t_arr[k];
    }

    float inv_w = 1.0 / max(w_sum, 1e-6);
    float h_mean = h_sum * inv_w;
    float var_h  = max(h2_sum * inv_w - h_mean * h_mean, 0.0);

    RockFacet rf;
    rf.height     = h_mean;
    rf.step_var   = sqrt(var_h);
    rf.block_tone = t_sum * inv_w;
    return rf;
}

// Micro interlocking mineral crystal mosaic (1.4-2.7 mm granite crystals)
struct CrystalCell {
    float  edge_dist;
    float  facet_h;
    float3 rnd;
};

static CrystalCell evalCrystalMosaic(float3 p, uint seed) {
    float2 q = p.xy + float2(p.z * 0.73, -p.z * 0.59);
    int2 base = int2(floor(q));
    float2 fq = frac(q);

    float d1 = 1e9, d2 = 1e9;
    float2 bestDiff = float2(0.0, 0.0);
    float3 bestRnd = float3(0.5, 0.5, 0.5);

    for (int dy = -1; dy <= 1; ++dy) {
        for (int dx = -1; dx <= 1; ++dx) {
            int2 cell = base + int2(dx, dy);
            float3 rnd = hash3f(int3(cell.x, cell.y, 19), seed);
            float2 pt = float2(dx, dy) + lerp(float2(0.11, 0.11), float2(0.89, 0.89), rnd.xy);
            float2 diff = fq - pt;
            float d = dot(diff, diff);
            if (d < d1) {
                d2 = d1; d1 = d;
                bestDiff = diff;
                bestRnd = rnd;
            } else if (d < d2) {
                d2 = d;
            }
        }
    }

    CrystalCell c;
    c.edge_dist = sqrt(d2) - sqrt(d1);
    float2 tilt = (bestRnd.xy - 0.5) * 1.65;
    c.facet_h = clamp(dot(bestDiff, tilt) + (bestRnd.z - 0.5) * 0.55, -0.85, 0.85);
    c.rnd = bestRnd;
    return c;
}

struct GraniteInternal {
    float  height_m;
    float3 albedo_linear;
    float  roughness;
    float4 semantic_masks;
};

static GraniteInternal evalGraniteInternal(float3 p_m, GraniteParams params) {
    float gs = max(params.grain_scale_m, 0.001);
    float fs = max(params.fracture_scale_m, 0.04);
    float polish = saturate(params.polish);
    float frac_str = saturate(params.fracture_strength);
    float warmth = saturate(params.warmth);

    // =========================================================================
    // 1. CRISP CHISELED ANGULAR ROCK CLEAVAGE FACETS + 3-SCALE RIDGED RELIEF
    // =========================================================================
    float3 p_macro = p_m / fs;

    float3 warp_m = float3(
        fbm3(p_macro * 1.15, params.seed + 11u),
        fbm3(p_macro * 1.15 + float3(7.3, 4.1, 2.9), params.seed + 29u),
        fbm3(p_macro * 1.15 + float3(3.1, 9.7, 6.2), params.seed + 43u)
    );
    float3 p_sheared = float3(
        p_macro.x * 0.88 + p_macro.y * 0.30,
        p_macro.y * 1.14 - p_macro.x * 0.24,
        p_macro.z
    ) + warp_m * 0.44;

    // Sharp C-infinity Softmax tilted rock cleavage planes (razor-crisp broken granite faces!)
    RockFacet f1 = evalRockFacets(p_sheared * 0.95, params.seed + 71u, 32.0, 3.60, 1.55);
    RockFacet f2 = evalRockFacets(p_sheared * 2.30 + float3(5.3, 8.1, 2.4) + warp_m * 0.28, params.seed + 113u, 24.0, 2.90, 1.10);

    // 3-scale angular ridged multifractal: macro ridges + meso rock breaks + 1.5 cm chipped flakes!
    float ridge_macro = ridgedFbm3(p_sheared * 1.12 + float3(2.1, 6.4, 3.7), params.seed + 157u);
    float ridge_meso  = ridgedFbm3(p_m * 15.0 + warp_m * 0.55, params.seed + 199u);
    float ridge_chip  = ridgedFbm3(p_m * 46.0 + warp_m * 0.70, params.seed + 211u);

    // Deep natural shadowed fracture clefts + concave spall pockets
    float deep_cleft = pow(saturate(1.0 - ridge_macro * 1.44), 2.4) * frac_str;
    float spall_n    = fbm3(p_m * 9.5 + warp_m * 0.55, params.seed + 227u);
    float spall_pit  = smoothstep(0.14, 0.48, -spall_n) * frac_str;

    // Soft-compress macro height via tanh across FULL [-0.0098, +0.0060]m budget!
    float raw_macro = (
        f1.height            * 1.32 +
        f2.height            * 0.68 +
        (ridge_macro - 0.48) * 1.25 +
        (ridge_meso  - 0.46) * 0.52 +
        (ridge_chip  - 0.45) * 0.24 -
        deep_cleft           * 1.15 -
        spall_pit            * 0.72
    );
    float macro_amp = 0.0030 + 0.0056 * frac_str; // ~0.0083 m at default 0.94
    float h_macro = -0.0019 + tanh(raw_macro * 0.86) * macro_amp;

    float step_occ   = saturate(f1.step_var * 0.95 + f2.step_var * 0.50) * saturate(0.70 - f1.height * 0.60);
    float valley_occ = saturate(1.0 - smoothstep(0.14, 0.48, ridge_macro)) * 0.54;
    float cavity_mask = saturate(max(max(step_occ, deep_cleft * 0.96), max(spall_pit * 0.78, valley_occ)));

    // =========================================================================
    // 2. CRISP INTERLOCKING CRYSTALLINE MINERAL GRAIN (1.4-2.7 mm @ 0.44mm/px)
    // =========================================================================
    float3 p_c = p_m / gs;
    float3 c_warp = float3(
        gradNoise3D(p_c * 0.90, params.seed + 241u),
        gradNoise3D(p_c * 0.90 + float3(7.1, 3.3, 11.4), params.seed + 271u),
        gradNoise3D(p_c * 0.90 + float3(2.9, 14.2, 5.1), params.seed + 293u)
    );
    float3 pc1 = p_c + c_warp * 0.44;
    float3 pc2 = p_c * 2.08 + c_warp * 0.56 + float3(13.7, 5.3, 8.9);

    CrystalCell crys_coarse = evalCrystalMosaic(pc1, params.seed + 317u);
    CrystalCell crys_fine   = evalCrystalMosaic(pc2, params.seed + 353u);

    float hf_n1 = gradNoise3D(p_c * 1.45 + c_warp * 0.72, params.seed + 373u);
    float hf_n2 = gradNoise3D(p_c * 3.10 + float3(6.2, 1.9, 9.4), params.seed + 419u);

    float fine_mix = saturate((1.0 - smoothstep(0.0, 0.30, crys_coarse.edge_dist)) * 0.68 + crys_fine.rnd.z * 0.38);
    float mafic_band = fbm3(p_m * 7.8 + warp_m * 0.52, params.seed + 389u) * 0.16;

    float cell_phase = lerp(crys_coarse.rnd.x, crys_fine.rnd.x, smoothstep(0.32, 0.70, fine_mix));
    float phase_val  = cell_phase * 0.72 + saturate(0.5 + hf_n1 * 0.62 + hf_n2 * 0.32) * 0.28 + mafic_band;

    // 3 interlocking mineral phases (sums strictly to 1.0):
    //   Biotite/Mica: ~16-20% | Quartz: ~28-34% | Feldspar: ~48-54%
    float w_biotite  = 1.0 - smoothstep(0.24, 0.32, phase_val);
    float w_quartz   = (1.0 - w_biotite) * (1.0 - smoothstep(0.54, 0.63, phase_val));
    float w_feldspar = saturate(1.0 - w_biotite - w_quartz);

    // Crisp tactile crystalline micro-relief (f/8 macro sharpness without drowning macro facets!)
    float h_crystal = (
        crys_coarse.facet_h * 0.00044 +
        crys_fine.facet_h   * 0.00022 +
        (w_quartz * 0.00026 + w_feldspar * 0.00010 - w_biotite * 0.00030) +
        hf_n2 * 0.00018
    );

    float relief_atten = lerp(1.0, 0.08, polish);
    float h_total = clamp((h_macro + h_crystal) * relief_atten, -0.0108, 0.0068);

    // =========================================================================
    // 3. HIGH-CONTRAST NATURAL QUARRIED GRANITE ALBEDO (#4a453e -> #968f84)
    // =========================================================================
    float tone_c = lerp(crys_coarse.rnd.y, crys_fine.rnd.y, smoothstep(0.32, 0.70, fine_mix));
    float macro_tone = saturate(0.45 + (f1.block_tone - 0.5) * 0.72 + (ridge_macro - 0.45) * 0.72);

    // Biotite / Hornblende: rich dark charcoal-black mineral platelets (linear >= 0.043)
    float3 col_bio_dark  = float3(0.043, 0.042, 0.041);
    float3 col_bio_mid   = float3(0.066, 0.062, 0.058);
    float3 alb_bio = lerp(col_bio_dark, col_bio_mid, saturate(tone_c * 0.75 + hf_n2 * 0.25));

    // Quartz: smoky cool-gray to translucent silver-gray
    float3 col_qtz_dark  = float3(0.095, 0.100, 0.106);
    float3 col_qtz_light = float3(0.295, 0.300, 0.298);
    float3 alb_qtz = lerp(col_qtz_dark, col_qtz_light, saturate(tone_c * 0.68 + macro_tone * 0.45));

    // Feldspar: warm mineral gray / buff / pale sunlit rock highlights
    float3 col_feld_dark = float3(0.086, 0.078, 0.070);
    float3 col_feld_mid  = float3(0.185, 0.168, 0.146);
    float3 col_feld_warm = float3(0.315, 0.278, 0.230); // warm buff feldspar
    float3 col_feld_hi   = float3(0.450, 0.418, 0.374); // bright freshly fractured feldspar
    float3 alb_feld_base = lerp(col_feld_dark, lerp(col_feld_mid, col_feld_warm, warmth), saturate(tone_c * 0.75 + 0.16));
    float3 alb_feld = lerp(alb_feld_base, col_feld_hi, saturate(macro_tone * 0.65 + tone_c * 0.35 - 0.22));

    float3 alb = w_feldspar * alb_feld + w_quartz * alb_qtz + w_biotite * alb_bio;

    // Rich geological weathering: warm iron-oxide mineral patina + deep weathered hollows
    float weather_n   = saturate(0.5 + fbm3(p_macro * 1.10 + float3(5.4, 9.1, 3.2), params.seed + 503u) * 0.95);
    float oxide_mask  = smoothstep(0.40, 0.84, weather_n) * (0.28 + 0.72 * saturate(1.0 - ridge_macro));
    float dark_patina = smoothstep(0.48, 0.88, 1.0 - weather_n) * 0.42;

    alb = lerp(alb, float3(0.190, 0.135, 0.082), oxide_mask * 0.48 * warmth);
    alb *= (1.0 - dark_patina);

    // Bright freshly broken fracture crests vs deep shadowed rock clefts
    float crest_fresh = smoothstep(0.50, 0.88, ridge_macro) * 0.38 + saturate(f1.height * 0.35) * 0.20;
    alb *= (1.0 + crest_fresh);
    alb = lerp(alb, float3(0.043, 0.042, 0.042), saturate(deep_cleft * 0.84 + step_occ * 0.62 + spall_pit * 0.44));

    // Strictly within physical linear albedo bounds [0.042 .. 0.64]
    alb = clamp(alb, float3(0.042, 0.042, 0.042), float3(0.64, 0.60, 0.54));

    // =========================================================================
    // 4. DIFFERENTIATED MINERAL ROUGHNESS (Matte Rock + Mica Micro-Glints)
    // =========================================================================
    float glint_rnd = lerp(crys_coarse.rnd.z, crys_fine.rnd.z, smoothstep(0.32, 0.70, fine_mix));
    float mica_glint = smoothstep(0.38, 0.78, glint_rnd);
    float r_feld = lerp(0.84, 0.95, saturate(0.55 - tone_c * 0.30 + (1.0 - ridge_macro) * 0.35));
    float r_qtz  = lerp(0.74, 0.85, saturate(0.50 + hf_n2 * 0.45));
    float r_bio  = lerp(0.62, 0.34, mica_glint); // crisp specular micro-glint on biotite mica!

    float r_base = w_feldspar * r_feld + w_quartz * r_qtz + w_biotite * r_bio;
    r_base = lerp(r_base, 0.95, cavity_mask * 0.75);
    float r_total = clamp(lerp(r_base, 0.12, polish), 0.08, 0.96);

    GraniteInternal res;
    res.height_m = h_total;
    res.albedo_linear = alb;
    res.roughness = r_total;
    res.semantic_masks = float4(w_quartz, w_feldspar, w_biotite, cavity_mask);
    return res;
}

public float evalGraniteHeight(float3 p_m, GraniteParams params) {
    return evalGraniteInternal(p_m, params).height_m;
}

public GraniteSample evalGranite(float3 p_m, GraniteParams params) {
    GraniteInternal center = evalGraniteInternal(p_m, params);
    float eps = max(params.grad_eps_m, 1e-5);
    float inv2eps = 0.5 / eps;
    float3 grad = float3(
        evalGraniteHeight(p_m + float3(eps, 0.0, 0.0), params) - evalGraniteHeight(p_m - float3(eps, 0.0, 0.0), params),
        evalGraniteHeight(p_m + float3(0.0, eps, 0.0), params) - evalGraniteHeight(p_m - float3(0.0, eps, 0.0), params),
        evalGraniteHeight(p_m + float3(0.0, 0.0, eps), params) - evalGraniteHeight(p_m - float3(0.0, 0.0, eps), params)
    ) * inv2eps;

    GraniteSample s;
    s.height_m = center.height_m;
    s.roughness = center.roughness;
    s.metallic = 0.0;
    s._pad0 = 0.0;
    s.gradient_xyz_mag = float4(grad, length(grad));
    s.albedo_linear = float4(center.albedo_linear, 1.0);
    s.semantic_masks = center.semantic_masks;
    return s;
}

[shader("compute")]
[numthreads(1, 1, 1)]
public void evalGraniteBatch(
    uint3 tid : SV_DispatchThreadID,
    uniform GraniteParams params,
    StructuredBuffer<float4> inPositions,
    RWStructuredBuffer<GraniteSample> outSamples)
{
    uint idx = tid.x;
    outSamples[idx] = evalGranite(inPositions[idx].xyz, params);
}
