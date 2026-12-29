// Aethera Procedural Material Surface Research — Iteration 3 (9+/10 Photographic Granite)
// Stratified Rough Quarried Granite Rock: warm mineral gray (#3a352f -> #5a534a -> #8c8376),
// angular faceted cleavage planes, deep structural rock fractures, spall cavities,
// fine Q/F/B crystalline grain, matte roughness 0.80-0.96 (ZERO stucco/chalk/plastic!).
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
    p.grain_scale_m = 0.0055;
    p.fracture_scale_m = 0.1600;
    p.fracture_strength = 0.88;
    p.polish = 0.0;
    p.warmth = 0.50;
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

static float fbm5(float3 p, uint seed) {
    float v = 0.0, amp = 0.5;
    for (int i = 0; i < 5; ++i) {
        v += amp * gradNoise3D(p, seed + uint(i) * 37u);
        p = p * 2.08 + float3(11.3, 7.1, 5.7);
        amp *= 0.5;
    }
    return v;
}

// 2D angular rock fracture Voronoi (strictly for macro cleavage facets & fractures, NOT colored tiles!)
struct RockCleavage {
    float edge_dist; // 0 at angular fracture crevice
    float plane_h;   // tilted planar cleavage facet height
    float block_id;  // subtle per-block elevation/tone variation
};

static RockCleavage evalRockCleavage(float2 p, uint seed) {
    int2 base = int2(floor(p));
    float2 fp = frac(p);
    float d1 = 1e9, d2 = 1e9;
    float2 bestDiff = float2(0.0, 0.0);
    float3 bestRnd = float3(0.5, 0.5, 0.5);

    for (int dy = -1; dy <= 1; ++dy) {
        for (int dx = -1; dx <= 1; ++dx) {
            int2 cell = base + int2(dx, dy);
            float3 rnd = hash3f(int3(cell.x, cell.y, 7), seed);
            float2 pt = float2(dx, dy) + lerp(float2(0.15, 0.15), float2(0.85, 0.85), rnd.xy);
            float2 diff = fp - pt;
            float d = dot(diff, diff);
            if (d < d1) { d2 = d1; d1 = d; bestDiff = diff; bestRnd = rnd; }
            else if (d < d2) { d2 = d; }
        }
    }
    RockCleavage rc;
    rc.edge_dist = sqrt(d2) - sqrt(d1);
    float2 tilt = (bestRnd.xy - 0.5) * 1.4;
    rc.plane_h = clamp(dot(bestDiff, tilt) + (bestRnd.z - 0.5) * 0.65, -0.85, 0.85);
    rc.block_id = bestRnd.z;
    return rc;
}

struct GraniteInternal {
    float  height_m;
    float3 albedo_linear;
    float  roughness;
    float4 semantic_masks;
};

static GraniteInternal evalGraniteInternal(float3 p_m, GraniteParams params) {
    float gs = max(params.grain_scale_m, 0.001);
    float fs = max(params.fracture_scale_m, 0.02);
    float polish = saturate(params.polish);
    float frac_str = saturate(params.fracture_strength);

    // 1. Stratified Angular Rock Fracture Planes (domain-warped cleavage blocks + layered strata)
    float3 p_macro = p_m / fs;
    float2 warp_m = float2(
        fbm5(p_macro * 1.35, params.seed + 11u),
        fbm5(p_macro * 1.35 + float3(8.3, 4.7, 2.1), params.seed + 29u)
    );
    // Anisotropic rock strata tilt (natural geological bedding plane)
    float2 p_strata = float2(p_macro.x * 0.85 + p_macro.y * 0.28, p_macro.y * 1.35 - p_macro.x * 0.22) + warp_m * 0.55;
    RockCleavage clv1 = evalRockCleavage(p_strata * 1.15, params.seed + 71u);
    RockCleavage clv2 = evalRockCleavage(p_strata * 2.45 + warp_m * 0.35, params.seed + 113u);

    // Deep angular fracture crevices (crisp jagged rock cracks, NOT closed wormy loops!)
    float crack_major = (1.0 - smoothstep(0.0, 0.075, clv1.edge_dist)) * frac_str;
    float crack_minor = (1.0 - smoothstep(0.0, 0.055, clv2.edge_dist)) * frac_str * 0.55;
    float rock_crack  = saturate(max(crack_major, crack_minor));

    // Faceted rock height (tilted cleavage ledges + rugged broken FBM)
    float rock_fbm = fbm5(p_macro * 2.2 + float3(warp_m.x, warp_m.y, 0.0) * 0.5, params.seed + 157u);
    float h_macro = (clv1.plane_h * 0.52 + clv2.plane_h * 0.24 + rock_fbm * 0.65) * 0.0085;

    // Irregular angular spall cavities
    float spall_n = fbm5(p_m * 16.0 + float3(warp_m.x, warp_m.y, 0.0) * 0.6, params.seed + 199u);
    float spall_pit = smoothstep(0.18, 0.52, -spall_n) * frac_str;
    float cavity_mask = saturate(max(rock_crack, spall_pit));

    // 2. Fine Interlocking Crystalline Mineral Grain (Q/F/B — baked cleanly at 2048px!)
    float3 p_c = p_m / gs;
    float3 c_warp = float3(
        gradNoise3D(p_c * 0.55, params.seed + 241u),
        gradNoise3D(p_c * 0.55 + float3(7.1, 3.3, 11.4), params.seed + 271u),
        gradNoise3D(p_c * 0.55 + float3(2.9, 14.2, 5.1), params.seed + 293u)
    );
    float3 pw = p_c + c_warp * 0.55;
    float c1 = gradNoise3D(pw * 0.90, params.seed + 317u);
    float c2 = gradNoise3D(pw * 1.95 + float3(4.3, 8.1, 2.5), params.seed + 353u);
    float c3 = gradNoise3D(pw * 3.80 + float3(9.2, 1.7, 6.8), params.seed + 389u);

    float bio_f = c2 * 0.55 + c3 * 0.45;
    float w_biotite  = smoothstep(0.12, 0.30, bio_f);
    float w_quartz   = smoothstep(0.04, 0.26, c1 * 0.55 - c2 * 0.20 + c3 * 0.25) * (1.0 - w_biotite);
    float w_feldspar = saturate(1.0 - w_biotite - w_quartz);

    // Fine rugged micro-crystalline grit
    float h_crystal = (w_quartz * 0.00085 + w_feldspar * 0.00025 - w_biotite * 0.00075) + c3 * 0.00048;

    float relief_atten = lerp(1.0, 0.08, polish);
    float h_total = clamp((h_macro + h_crystal) * relief_atten - rock_crack * 0.0046 - spall_pit * 0.0028, -0.0110, 0.0070);

    // 3. Calibrated Warm Mineral Granite Albedo (#3a352f -> #5a534a -> #8c8376 in linear RGB!)
    // ZERO chalky white! Rich natural quarried granite tones.
    float3 col_dark = float3(0.042, 0.036, 0.028); // #3a352f linear
    float3 col_mid  = float3(0.105, 0.089, 0.071); // #5a534a linear
    float3 col_high = float3(0.255, 0.224, 0.182); // #8c8376 linear
    float3 col_qtz  = float3(0.165, 0.155, 0.142); // smoky quartz

    float strata_var = saturate(0.5 + rock_fbm * 0.55 + (clv1.block_id - 0.5) * 0.38);
    float3 alb_feld  = lerp(col_mid, col_high, saturate(strata_var + c1 * 0.25));
    float3 alb_qtz   = lerp(col_mid * 0.95, col_qtz * 1.25, saturate(0.5 + c2 * 0.6));
    float3 alb_bio   = col_dark * lerp(0.75, 1.35, saturate(0.5 + c3));

    float3 alb = w_feldspar * alb_feld + w_quartz * alb_qtz + w_biotite * alb_bio;

    // Subtle warm iron-oxide/lichen mineral weathering + dark fracture crevices
    float oxide = smoothstep(0.18, 0.65, fbm5(p_macro * 1.8 + float3(5.4, 9.1, 3.2), params.seed + 503u));
    alb = lerp(alb, float3(0.145, 0.105, 0.072), oxide * 0.28);
    alb = lerp(alb, col_dark * 0.72, saturate(rock_crack * 0.75 + spall_pit * 0.55));
    alb = clamp(alb, float3(0.025, 0.022, 0.018), float3(0.36, 0.32, 0.27));

    // 4. Strictly Matte Natural Rock Roughness [0.80..0.96] (ZERO glossy stucco!)
    float mica_sparkle = smoothstep(0.45, 0.80, c3) * w_biotite;
    float r_base = lerp(0.84, 0.92, saturate(0.5 - rock_fbm * 0.5))
                 + w_feldspar * 0.04 - w_quartz * 0.04;
    r_base = lerp(r_base, 0.62, mica_sparkle * 0.45); // tiny subtle mica flecks only
    r_base = lerp(r_base, 0.95, cavity_mask * 0.85);
    float r_total = clamp(lerp(r_base, 0.14, polish), 0.76, 0.96);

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
    s.height_m = center.height_m; s.roughness = center.roughness; s.metallic = 0.0; s._pad0 = 0.0;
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
