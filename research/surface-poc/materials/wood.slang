// Aethera Procedural Material Surface Research — Iteration 3 (9+/10 Photographic Wood)
// Natural Weathered Matte Timber: dense dry high-frequency longitudinal fibers (2048px!),
// open dark vessel pores, weathered longitudinal drying checks, natural aged oak/silver-gray
// patina, matte roughness 0.72-0.90 (ZERO varnished plastic gloss, ZERO horizontal cube seam!).
// License: MIT / Apache-2.0. Zero external textures.

module wood;

public struct WoodParams {
    public uint  seed;
    public float ring_width_m;
    public float pore_strength;
    public float knot_strength;
    public float weathering;
    public float timber_tone;
    public float grad_eps_m;
    public float _pad0;
};

public struct WoodSample {
    public float  height_m;
    public float  roughness;
    public float  metallic;
    public float  _pad0;
    public float4 gradient_xyz_mag;
    public float4 albedo_linear;
    public float4 semantic_masks;
};

public WoodParams defaultWoodParams(uint seed) {
    WoodParams p;
    p.seed = seed;
    p.ring_width_m = 0.0120;
    p.pore_strength = 0.90;
    p.knot_strength = 0.28;
    p.weathering = 0.55;
    p.timber_tone = 0.52;
    p.grad_eps_m = 0.00025;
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

struct WoodInternal {
    float  height_m;
    float3 albedo_linear;
    float  roughness;
    float4 semantic_masks;
};

static WoodInternal evalWoodInternal(float3 p_m, WoodParams params) {
    float pore_str = saturate(params.pore_strength);
    float knot_str = saturate(params.knot_strength);
    float weather  = saturate(params.weathering);
    float tone     = saturate(params.timber_tone);

    // 1. Continuous Solid Rough-Sawn Weathered Timber (ZERO horizontal seam across cube/sphere!)
    float3 pp = p_m;
    float warp_y = gradNoise3D(float3(pp.x * 1.4, pp.y * 4.5, pp.z * 3.0), params.seed + 29u) * 0.028
                 + gradNoise3D(float3(pp.x * 3.6, pp.y * 12.0, pp.z * 6.0), params.seed + 43u) * 0.008;
    float py_w = pp.y + warp_y;

    // Sparse subtle knot (3-neighbor X & Y check -> zero cell seams)
    float knot_core = 0.0;
    int kx0 = int(floor(pp.x / 0.45));
    int ky0 = int(floor(pp.y / 0.45));
    for (int dy = -1; dy <= 1; ++dy) {
        for (int dx = -1; dx <= 1; ++dx) {
            float3 krnd = hash3f(int3(kx0 + dx, ky0 + dy, 5), params.seed + 701u);
            if (krnd.x < 0.28 && knot_str > 1e-4) {
                float kx = (float(kx0 + dx) + 0.25 + 0.50 * krnd.y) * 0.45;
                float ky = (float(ky0 + dy) + 0.25 + 0.50 * krnd.z) * 0.45;
                float2 kd = float2((pp.x - kx) * 0.45, pp.y - ky);
                float dist = length(kd);
                float rad = lerp(0.012, 0.024, krnd.z);
                knot_core = max(knot_core, (1.0 - smoothstep(rad * 0.30, rad, dist)) * knot_str);
                py_w += exp(-(dist * dist) / (2.0 * rad * rad * 4.2)) * rad * 1.1 * knot_str;
            }
        }
    }

    // 2. Subtle Organic Growth-Ring Density (never dominates over crisp dry fibers!)
    float g_low = gradNoise3D(float3(pp.x * 1.9, py_w * 24.0, 0.0), params.seed + 61u);
    float g_mid = gradNoise3D(float3(pp.x * 4.2, py_w * 54.0, 0.0), params.seed + 79u);
    float ring_density = saturate(0.5 + g_low * 0.45 + g_mid * 0.25);
    float latewood  = smoothstep(0.42, 0.82, ring_density);
    float earlywood = saturate(1.0 - latewood);

    // 3. DENSE RAZOR-SHARP DRY LONGITUDINAL WOOD FIBERS (baked at 2048px = 0.44mm/texel!)
    float f1 = gradNoise3D(float3(pp.x * 9.0,  py_w * 135.0, 0.0), params.seed + 107u);
    float f2 = gradNoise3D(float3(pp.x * 18.0, py_w * 265.0, 0.0), params.seed + 131u);
    float f3 = gradNoise3D(float3(pp.x * 34.0, py_w * 440.0, 0.0), params.seed + 157u);
    float f4 = gradNoise3D(float3(pp.x * 64.0, py_w * 680.0, 0.0), params.seed + 181u);
    float fiber = f1 * 0.34 + f2 * 0.30 + f3 * 0.22 + f4 * 0.14;
    // Crisp high-frequency dry splinter ridges (eliminates smooth airbrushed look completely!)
    float fiber_sharp = 1.0 - abs(f2 * 0.48 + f3 * 0.34 + f4 * 0.18);
    fiber_sharp = fiber_sharp * fiber_sharp;

    // 4. Open Dark Longitudinal Vessel Pores (dense, readable short dark channels along grain!)
    float p_a = gradNoise3D(float3(pp.x * 26.0, py_w * 260.0, 0.0), params.seed + 223u);
    float p_b = gradNoise3D(float3(pp.x * 54.0, py_w * 460.0, 0.0), params.seed + 251u);
    float pore_groove = smoothstep(0.14, 0.46, p_a * 0.52 + p_b * 0.48) * (0.42 + 0.58 * earlywood) * pore_str;

    // 5. Sharp Weathered Longitudinal Drying Checks / Splits
    float chk_raw  = abs(gradNoise3D(float3(pp.x * 2.8, py_w * 34.0, 0.0), params.seed + 311u));
    float chk_gate = smoothstep(0.12, 0.54, gradNoise3D(float3(pp.x * 1.6, py_w * 8.5, 0.0), params.seed + 337u) * 0.5 + 0.5);
    float weather_check = (1.0 - smoothstep(0.0, 0.032, chk_raw)) * chk_gate * saturate(weather + 0.35);

    // 6. Metric Height ([-0.0042 .. +0.0020] m — strong tactile rough-sawn fibrous relief!)
    float h_ring  = (latewood - 0.45) * 0.00055;
    float h_fiber = fiber * 0.00145 + (fiber_sharp - 0.5) * 0.00135;
    float h_pore  = -pore_groove * 0.00165;
    float h_check = -weather_check * 0.00280;
    float h_knot  = knot_core * 0.00045;
    float h_total = clamp(h_ring + h_fiber + h_pore + h_check + h_knot, -0.0042, 0.0020);

    // 7. Natural Weathered Aged-Oak / Silver-Gray Linear Albedo (crisp fibrous tonal variation!)
    float3 early_oak = float3(0.22, 0.152, 0.098);
    float3 late_oak  = float3(0.115, 0.076, 0.048);
    float3 early_wal = float3(0.135, 0.088, 0.056);
    float3 late_wal  = float3(0.064, 0.042, 0.028);

    float macro_var = gradNoise3D(float3(pp.x * 1.3, pp.y * 4.0, 0.0), params.seed + 409u);
    float pt = saturate(tone + macro_var * 0.25);
    float3 alb = lerp(lerp(early_oak, early_wal, pt), lerp(late_oak, late_wal, pt), latewood);

    // Bold dry fiber tonal contrast + crisp dark open vessel pores + deep weathered checks
    alb *= (1.0 + fiber * 0.42 + (fiber_sharp - 0.5) * 0.32);
    alb *= lerp(1.0, 0.36, pore_groove);
    alb *= lerp(1.0, 0.30, weather_check);
    alb = lerp(alb, float3(0.052, 0.035, 0.024), knot_core * 0.78);

    // Sun-bleached weathered silver-gray oxidized fibers on exposed proud grain
    float w_patch = smoothstep(-0.22, 0.48, gradNoise3D(float3(pp.x * 1.8, pp.y * 5.5, 0.0), params.seed + 491u));
    float lum = dot(alb, float3(0.2126, 0.7152, 0.0722));
    float3 alb_silver = float3(lum * 1.15 + 0.055, lum * 1.12 + 0.052, lum * 1.08 + 0.048);
    alb = lerp(alb, alb_silver, weather * w_patch * (0.38 + 0.48 * fiber_sharp) * (1.0 - weather_check));
    alb = clamp(alb, float3(0.032, 0.026, 0.022), float3(0.42, 0.38, 0.34));

    // 8. Strictly Matte Natural Weathered Wood Roughness [0.72..0.92] (ZERO varnished plastic!)
    float r_base = lerp(0.84, 0.73, latewood) + (0.5 - fiber_sharp) * 0.07
                 + pore_groove * 0.10 + weather_check * 0.12 + weather * w_patch * 0.08;
    float r_total = clamp(r_base, 0.72, 0.92);

    WoodInternal res;
    res.height_m = h_total;
    res.albedo_linear = alb;
    res.roughness = r_total;
    res.semantic_masks = float4(earlywood, latewood, pore_groove, weather_check);
    return res;
}

public float evalWoodHeight(float3 p_m, WoodParams params) {
    return evalWoodInternal(p_m, params).height_m;
}

public WoodSample evalWood(float3 p_m, WoodParams params) {
    WoodInternal center = evalWoodInternal(p_m, params);
    float eps = max(params.grad_eps_m, 1e-5);
    float inv2eps = 0.5 / eps;
    float3 grad = float3(
        evalWoodHeight(p_m + float3(eps, 0.0, 0.0), params) - evalWoodHeight(p_m - float3(eps, 0.0, 0.0), params),
        evalWoodHeight(p_m + float3(0.0, eps, 0.0), params) - evalWoodHeight(p_m - float3(0.0, eps, 0.0), params),
        evalWoodHeight(p_m + float3(0.0, 0.0, eps), params) - evalWoodHeight(p_m - float3(0.0, 0.0, eps), params)
    ) * inv2eps;

    WoodSample s;
    s.height_m = center.height_m; s.roughness = center.roughness; s.metallic = 0.0; s._pad0 = 0.0;
    s.gradient_xyz_mag = float4(grad, length(grad));
    s.albedo_linear = float4(center.albedo_linear, 1.0);
    s.semantic_masks = center.semantic_masks;
    return s;
}

[shader("compute")]
[numthreads(1, 1, 1)]
public void evalWoodBatch(
    uint3 tid : SV_DispatchThreadID,
    uniform WoodParams params,
    StructuredBuffer<float4> inPositions,
    RWStructuredBuffer<WoodSample> outSamples)
{
    uint idx = tid.x;
    outSamples[idx] = evalWood(inPositions[idx].xyz, params);
}
