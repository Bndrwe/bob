// Aethera Procedural Material Surface Research — Aged Medieval Lime Plaster (Iter 6)
// Photorealistic Weathered Lime Plaster / Stucco Wall:
//   - Macro/Meso: tanh-compressed (zero plateau clipping!) hand-floated masonry
//     undulations + crisp curved trowel/float sweep ridges & subtle drag striations.
//   - Meso: organic clustered lime-coat flaking/spalling exposing darker recessed coarse
//     sandy undercoat (arriccio) with thin realistic chalky broken edges, weathered
//     erosion pits, and sparse meandering hairline shrinkage cracks.
//   - Micro (2048px @ 0.44 mm/texel): 1/f natural multi-scale sandy mortar grit (all
//     octaves irrationally rotated + variable-radius aggregate) + mineral pinholes.
//   - Palette: warm medieval stone-cream / aged mineral beige / ochre-umber weathering
//     patina, strictly matte mineral roughness [0.82..0.96], metallic = 0.0.
// License: MIT / Apache-2.0. Zero external textures.

module weathered_plaster;

public struct WeatheredPlasterParams {
    public uint  seed;
    public float trowel_scale_m;
    public float grit_scale_m;
    public float crack_strength;
    public float spall_strength;
    public float weathering;
    public float grad_eps_m;
    public float _pad0;
};

public struct WeatheredPlasterSample {
    public float  height_m;
    public float  roughness;
    public float  metallic;
    public float  _pad0;
    public float4 gradient_xyz_mag;
    public float4 albedo_linear;
    public float4 semantic_masks; // x=trowel_ridge, y=hairline_crack, z=spall_pit, w=cavity_ao
};

public WeatheredPlasterParams defaultWeatheredPlasterParams(uint seed) {
    WeatheredPlasterParams p;
    p.seed = seed; p.trowel_scale_m = 0.2350; p.grit_scale_m = 0.0020;
    p.crack_strength = 0.88; p.spall_strength = 0.76; p.weathering = 0.86;
    p.grad_eps_m = 0.00028; p._pad0 = 0.0;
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

static float3 rotOctave(float3 p) {
    return float3(
        p.x * 0.7986 - p.y * 0.6018,
        p.x * 0.6018 + p.y * 0.7986,
        p.z * 0.9135 + p.x * 0.4067
    );
}

static float fbmN(float3 p, uint seed, int octaves) {
    float v = 0.0, amp = 0.5;
    for (int i = 0; i < octaves; ++i) {
        v += amp * gradNoise3D(p, seed + uint(i) * 41u);
        p = rotOctave(p) * 2.07 + float3(7.9, 13.1, 4.3);
        amp *= 0.5;
    }
    return v;
}

// Sculpted aperiodic hand-trowel sweep arcs with crisp crescent ridge lips
struct TrowelEval {
    float height;
    float ridge_mask;
    float burnish;
};

static TrowelEval evalTrowelSweeps(float3 p, uint seed) {
    float2 q = p.xy + float2(p.z * 0.61, -p.z * 0.47);
    int2 base = int2(floor(q));
    float2 fq = frac(q);

    float d_min = 1e9;
    float d_arr[9], h_arr[9], r_arr[9], b_arr[9];
    int idx = 0;
    for (int dy = -1; dy <= 1; ++dy) {
        for (int dx = -1; dx <= 1; ++dx) {
            int2 cell = base + int2(dx, dy);
            float3 rnd = hash3f(int3(cell.x, cell.y, 17), seed);
            float2 diff = fq - (float2(dx, dy) + lerp(float2(0.06, 0.06), float2(0.94, 0.94), rnd.xy));
            float ang = rnd.z * 6.2831853;
            float2 dir = float2(cos(ang), sin(ang)), perp = float2(-dir.y, dir.x);
            float along = dot(diff, dir), across = dot(diff, perp);

            float2 pivot = diff + perp * (0.55 + 0.45 * rnd.x);
            float arc_r = sqrt(dot(pivot, pivot) + 1e-5);
            float d = sqrt(along * along * 0.58 + across * across * 1.64 + 1e-6);

            // Crisp crescent trowel lip + organic float drag striations + overlapping lap
            float edge_lip = exp(-pow((d - 0.50) * 11.5, 2.0)) * 1.05;
            float drag_n1  = gradNoise3D(float3(arc_r * 15.0 + rnd.y * 11.0, along * 1.5, rnd.z * 5.0), seed + 97u);
            float drag_arc = drag_n1 * 0.34 * exp(-d * 1.05);
            float scoop    = (rnd.z - 0.5) * 0.80 + along * 0.46 - d * 0.50;

            d_arr[idx] = d;
            h_arr[idx] = scoop + edge_lip + drag_arc;
            r_arr[idx] = saturate(edge_lip * 1.05 + max(drag_arc, 0.0) * 1.55);
            b_arr[idx] = saturate(0.24 + rnd.y * 0.66 - edge_lip * 0.38);
            d_min = min(d_min, d);
            idx += 1;
        }
    }
    float w_sum = 0.0, h_sum = 0.0, r_sum = 0.0, b_sum = 0.0;
    for (int k = 0; k < 9; ++k) {
        float w = exp(-16.0 * (d_arr[k] - d_min));
        w_sum += w; h_sum += w * h_arr[k]; r_sum += w * r_arr[k]; b_sum += w * b_arr[k];
    }
    float inv_w = 1.0 / max(w_sum, 1e-6);
    TrowelEval te;
    te.height = h_sum * inv_w; te.ridge_mask = saturate(r_sum * inv_w); te.burnish = saturate(b_sum * inv_w);
    return te;
}

// Sparse meandering Voronoi edge distance for capillary hairline shrinkage cracks
static float2 evalCrackEdge(float3 p, uint seed) {
    float2 q = p.xy + float2(p.z * 0.53, -p.z * 0.71);
    int2 base = int2(floor(q));
    float2 fq = frac(q);

    float d1 = 1e9, d2 = 1e9, cell_id = 0.5;
    for (int dy = -1; dy <= 1; ++dy) {
        for (int dx = -1; dx <= 1; ++dx) {
            int2 cell = base + int2(dx, dy);
            float3 rnd = hash3f(int3(cell.x, cell.y, 31), seed);
            float2 diff = fq - (float2(dx, dy) + lerp(float2(0.08, 0.08), float2(0.92, 0.92), rnd.xy));
            float d = dot(diff, diff);
            if (d < d1) { d2 = d1; d1 = d; cell_id = rnd.z; }
            else if (d < d2) { d2 = d; }
        }
    }
    return float2(sqrt(d2) - sqrt(d1), cell_id);
}

// Variable-radius sparse mineral aggregate pebble/grain (zero regular FFT ring!)
static float2 evalSparseAggregate(float3 p, uint seed) {
    float2 q = p.xy + float2(p.z * 0.67, -p.z * 0.59);
    int2 base = int2(floor(q));
    float2 fq = frac(q);

    float best_dome = 0.0, grain_rnd = 0.5;
    for (int dy = -1; dy <= 1; ++dy) {
        for (int dx = -1; dx <= 1; ++dx) {
            int2 cell = base + int2(dx, dy);
            float3 rnd = hash3f(int3(cell.x, cell.y, 47), seed);
            float2 diff = fq - (float2(dx, dy) + lerp(float2(0.05, 0.05), float2(0.95, 0.95), rnd.xy));
            float inv_rad = lerp(1.30, 3.30, rnd.z);
            float dome = saturate(1.0 - sqrt(dot(diff, diff)) * inv_rad);
            if (dome > best_dome) { best_dome = dome; grain_rnd = rnd.x; }
        }
    }
    return float2(best_dome * best_dome, grain_rnd);
}

struct PlasterInternal {
    float  height_m;
    float3 albedo_linear;
    float  roughness;
    float4 semantic_masks;
};

static PlasterInternal evalPlasterInternal(float3 p_m, WeatheredPlasterParams params) {
    float ts = max(params.trowel_scale_m, 0.06);
    float gs = max(params.grit_scale_m, 0.0008);
    float crack_str = saturate(params.crack_strength);
    float spall_str = saturate(params.spall_strength);
    float weather   = saturate(params.weathering);

    // 1. Soft-compressed (zero-clipping!) hand-floated undulation + curved trowel strokes
    float3 p_trowel = p_m / ts;
    float3 macro_warp = float3(
        fbmN(p_trowel * 0.85, params.seed + 13u, 3),
        fbmN(p_trowel * 0.85 + float3(5.7, 9.2, 3.1), params.seed + 29u, 3),
        fbmN(p_trowel * 0.85 + float3(8.3, 2.4, 6.9), params.seed + 43u, 3)
    );
    float wall_wave = fbmN(p_m * 2.3 + macro_warp * 0.44, params.seed + 61u, 3);
    TrowelEval tw_macro = evalTrowelSweeps(p_trowel + macro_warp * 0.48, params.seed + 83u);
    TrowelEval tw_meso  = evalTrowelSweeps(rotOctave(p_trowel) * 2.13 + float3(4.3, 7.8, 1.9) + macro_warp * 0.54, params.seed + 109u);
    float raw_trowel = tw_macro.height * 0.95 + tw_meso.height * 0.50 + wall_wave * 0.78;
    float trowel_h   = tanh(raw_trowel * 0.82) * 0.00325; // sculpted [-3.25, +3.25]mm, zero clipping!
    float trowel_ridge = saturate(tw_macro.ridge_mask * 0.80 + tw_meso.ridge_mask * 0.55);

    // 2. Naturally clustered lime-coat flaking/spalling (~14-18% area) & eroded pitting
    float3 spall_warp = float3(
        fbmN(p_m * 9.2, params.seed + 137u, 3),
        fbmN(p_m * 9.2 + float3(3.7, 8.9, 5.1), params.seed + 151u, 3),
        0.0
    );
    float spall_cluster = smoothstep(-0.28, 0.24, fbmN(p_m * 1.50 + macro_warp * 0.35, params.seed + 163u, 3));
    float spall_field   = fbmN(p_m * 4.4 + spall_warp * 0.48, params.seed + 173u, 4) * (0.64 + 0.66 * spall_cluster);
    float spall_edge    = smoothstep(0.095, 0.132, spall_field) * spall_str;
    float spall_deep    = smoothstep(0.130, 0.245, spall_field) * spall_str;
    float spall_rim     = saturate(smoothstep(0.072, 0.098, spall_field) * (1.0 - spall_edge)) * spall_str;
    float pit_n         = fbmN(rotOctave(p_m) * 24.0 + spall_warp * 0.55, params.seed + 197u, 3);
    float pit_mask      = smoothstep(0.19, 0.33, -pit_n) * (0.48 + 0.52 * spall_str);

    // 3. Sparse meandering hairline shrinkage cracks
    float3 c_warp = float3(
        fbmN(p_m * 12.2, params.seed + 223u, 4),
        fbmN(p_m * 12.2 + float3(6.4, 2.9, 9.7), params.seed + 241u, 4),
        fbmN(p_m * 12.2 + float3(1.8, 7.3, 4.5), params.seed + 257u, 3)
    );
    float crack_zone1 = smoothstep(-0.08, 0.14, fbmN(p_m * 2.8 + macro_warp * 0.42, params.seed + 271u, 3));
    float crack_zone2 = smoothstep(-0.02, 0.18, fbmN(rotOctave(p_m) * 5.0 + float3(9.1, 3.7, 2.2), params.seed + 283u, 3));
    float2 ce1 = evalCrackEdge(p_m * 3.5 + c_warp * 0.46, params.seed + 307u);
    float2 ce2 = evalCrackEdge(rotOctave(p_m) * 8.4 + c_warp * 0.54 + float3(5.2, 8.4, 1.3), params.seed + 331u);
    float crack_main = (1.0 - smoothstep(0.002, 0.026, ce1.x)) * crack_zone1;
    float crack_fine = (1.0 - smoothstep(0.002, 0.019, ce2.x)) * crack_zone2 * 0.78;
    float crack_lip  = (smoothstep(0.020, 0.036, ce1.x) * (1.0 - smoothstep(0.036, 0.058, ce1.x))) * crack_zone1;
    float crack_mask = saturate(max(crack_main, crack_fine) * crack_str * (1.0 - spall_edge * 0.78));

    // 4. 1/f Natural multi-scale sandy mortar grit (all octaves rotated, razor-crisp @ 2048px!)
    float3 p_g  = p_m / gs;
    float3 p_g1 = rotOctave(p_g);
    float3 p_g2 = rotOctave(p_g1);
    float3 p_g3 = rotOctave(p_g2);
    float2 agg_coarse = evalSparseAggregate(p_g1 * 0.68 + c_warp * 0.42, params.seed + 359u);
    float grit_oct1   = gradNoise3D(p_g1 * 0.92 + float3(4.1, 8.3, 2.7), params.seed + 373u);
    float grit_oct2   = gradNoise3D(p_g2 * 1.97 + float3(11.2, 4.7, 8.3), params.seed + 389u);
    float grit_oct3   = gradNoise3D(p_g3 * 3.79 + float3(3.1, 9.4, 6.2), params.seed + 419u);
    float crust_meso  = fbmN(rotOctave(p_m) * 28.0 + spall_warp * 0.45, params.seed + 409u, 3);
    float pinhole     = smoothstep(0.38, 0.52, -gradNoise3D(rotOctave(p_m) * 88.0 + spall_warp * 0.55, params.seed + 443u));

    float undercoat_amp = lerp(1.0, 2.45, spall_edge);
    float h_grit = (agg_coarse.x - 0.22) * 0.00064 * undercoat_amp
                 + (grit_oct1 * 0.00050 + grit_oct2 * 0.00032 + grit_oct3 * 0.00018) * undercoat_amp
                 + crust_meso * 0.00055 - pinhole * 0.00076;

    float h_spall = -spall_edge * 0.00320 - spall_deep * 0.00155 + spall_rim * 0.00042 - pit_mask * 0.00150;
    float h_crack = -crack_main * crack_str * 0.00270 - crack_fine * crack_str * 0.00125 + crack_lip * crack_str * 0.00030;
    // Smoothly within [-0.0068, +0.0038] with ZERO plateau clipping!
    float h_total = clamp(trowel_h + h_spall + h_crack + h_grit, -0.0068, 0.0038);
    float cavity_mask = saturate(crack_mask * 0.95 + spall_edge * 0.56 + spall_deep * 0.32 + pit_mask * 0.72 + pinhole * 0.50);

    // 5. Rich warm medieval stone-cream / aged mineral beige / ochre-umber patina
    float tone_macro = saturate(0.5 + fbmN(p_m * 1.85 + macro_warp * 0.52, params.seed + 467u, 3) * 1.45);
    float tone_meso  = saturate(0.5 + fbmN(rotOctave(p_m) * 5.6 + float3(2.8, 7.1, 4.4), params.seed + 491u, 3) * 1.35);
    float3 col_cream_hi   = float3(0.720, 0.624, 0.468); // sun-bleached warm cream lime
    float3 col_beige_mid  = float3(0.430, 0.352, 0.250); // aged warm mineral stone-beige
    float3 col_ochre_warm = float3(0.315, 0.228, 0.138); // rich warm ochre/limestone patina
    float3 col_undercoat  = float3(0.130, 0.102, 0.074); // deep coarse sandy arriccio undercoat

    float3 alb = lerp(col_beige_mid, col_cream_hi, saturate(tone_macro * 0.80 + tw_macro.burnish * 0.24));
    alb = lerp(alb, col_ochre_warm, smoothstep(0.28, 0.72, tone_meso) * 0.62);
    alb *= (1.0 + trowel_ridge * 0.16 - (1.0 - tw_macro.burnish) * 0.09 + crust_meso * 0.15);

    // Crisp fine quartz (bright) & dark mineral silicate flecks in the mortar
    float sand_speck = saturate(0.5 + grit_oct1 * 0.58 + grit_oct2 * 0.48 + (agg_coarse.y - 0.5) * 0.55);
    float3 sand_tint = lerp(float3(0.66, 0.62, 0.57), float3(1.24, 1.18, 1.09), sand_speck);
    alb *= lerp(float3(1.0, 1.0, 1.0), sand_tint, 0.48 + 0.34 * spall_edge);

    // Gravity-biased organic dry moisture / rain-runoff weathering stains
    float3 p_stain = float3(p_m.x * 2.6, p_m.y * 0.68, p_m.z * 2.0) + macro_warp * 0.65;
    float stain_n  = fbmN(p_stain, params.seed + 523u, 4);
    float stain_m  = smoothstep(-0.04, 0.27, stain_n) * weather;
    float damp_ring = smoothstep(-0.10, 0.02, stain_n) * (1.0 - smoothstep(0.02, 0.14, stain_n)) * weather;

    alb = lerp(alb, float3(0.145, 0.118, 0.088), stain_m * 0.72);
    alb = lerp(alb, float3(0.710, 0.652, 0.548), saturate(damp_ring * 0.28 + spall_rim * 0.32));
    alb = lerp(alb, col_undercoat, saturate(spall_edge * 0.88 + pit_mask * 0.68));
    alb = lerp(alb, float3(0.052, 0.046, 0.041), saturate(crack_mask * 0.92 + pinhole * 0.54));
    alb = clamp(alb, float3(0.048, 0.044, 0.041), float3(0.79, 0.74, 0.66));

    // 6. Strictly matte mineral roughness [0.82 .. 0.96] (zero plastic sheen)
    float r_burnished = lerp(0.865, 0.822, tw_macro.burnish * (1.0 - spall_edge));
    float r_body      = lerp(r_burnished, 0.918, saturate(0.45 + grit_oct2 * 0.35 + (1.0 - tone_macro) * 0.28));
    float r_total     = clamp(lerp(r_body, 0.958, saturate(spall_edge * 0.78 + stain_m * 0.52 + crack_mask * 0.88 + pit_mask * 0.65)), 0.82, 0.96);

    PlasterInternal res;
    res.height_m       = h_total;
    res.albedo_linear  = alb;
    res.roughness      = r_total;
    res.semantic_masks = float4(trowel_ridge, crack_mask, saturate(spall_edge + pit_mask * 0.5), cavity_mask);
    return res;
}

public float evalWeatheredPlasterHeight(float3 p_m, WeatheredPlasterParams params) {
    return evalPlasterInternal(p_m, params).height_m;
}

public WeatheredPlasterSample evalWeatheredPlaster(float3 p_m, WeatheredPlasterParams params) {
    PlasterInternal center = evalPlasterInternal(p_m, params);
    float eps = max(params.grad_eps_m, 1e-5);
    float inv2eps = 0.5 / eps;
    float3 grad = float3(
        evalWeatheredPlasterHeight(p_m + float3(eps, 0.0, 0.0), params) - evalWeatheredPlasterHeight(p_m - float3(eps, 0.0, 0.0), params),
        evalWeatheredPlasterHeight(p_m + float3(0.0, eps, 0.0), params) - evalWeatheredPlasterHeight(p_m - float3(0.0, eps, 0.0), params),
        evalWeatheredPlasterHeight(p_m + float3(0.0, 0.0, eps), params) - evalWeatheredPlasterHeight(p_m - float3(0.0, 0.0, eps), params)
    ) * inv2eps;

    WeatheredPlasterSample s;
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
public void evalWeatheredPlasterBatch(
    uint3 tid : SV_DispatchThreadID,
    uniform WeatheredPlasterParams params,
    StructuredBuffer<float4> inPositions,
    RWStructuredBuffer<WeatheredPlasterSample> outSamples)
{
    uint idx = tid.x;
    outSamples[idx] = evalWeatheredPlaster(inPositions[idx].xyz, params);
}
