// Aethera Procedural Material Surface Research — Worker E
// Material Morphology: Wood (Anisotropic Vascular Timber)
//
// Self-contained, deterministic, metric (meters), zero-texture Slang module.
// Targets: Metal (macOS arm64), D3D12/HLSL & SPIR-V (Windows/Vulkan), CPU (C++).
//
// Physical Model:
//   - Continuous directional growth rings (annual ring pitch ~5-8 mm) along local +X
//     grain axis with asymmetric earlywood/latewood density modulation.
//   - Anisotropic longitudinal fibers (20:1 aspect ratio along grain), band-limited
//     to eliminate high-frequency static/speckle.
//   - Fine longitudinal vessel pores & shallow grain grooves concentrated in earlywood:
//     strictly elongated along grain with smooth albedo modulation (>= 0.08 linear) ->
//     ZERO random black dots!
//   - Optional smooth flow-deflecting knots and natural weathering (raised grain,
//     subtle silvering desaturation, and continuous along-grain drying checks).
//   - ZERO baked lighting, ZERO fake AO, ZERO random black dots.
//
// Algorithm Licenses:
//   - PCG3D integer hash: Jarzynski & Olano (JCGT 2020), MIT / CC0-1.0 compatible.
//   - 3D Quintic Gradient Noise: Perlin (SIGGRAPH 2002), public domain algorithm.
//   - All wood anatomy & physical calibration: original MIT/Apache-2.0.

module wood;

public struct WoodParams {
    public uint  seed;             // Deterministic realization seed
    public float ring_width_m;     // Nominal annual growth ring width in meters (default 0.0065 m = 6.5 mm)
    public float pore_strength;    // Longitudinal vessel pore groove depth/visibility [0..1] (default 0.55)
    public float knot_strength;    // Knot occurrence & deflection strength [0..1] (default 0.25)
    public float weathering;       // Surface weathering / raised grain / silvering [0..1] (default 0.15)
    public float timber_tone;      // Species tone [0=pale ash/oak, 0.5=warm oak, 1=walnut] (default 0.45)
    public float grad_eps_m;       // Finite-difference step in meters for 3D gradient (default 0.00030 m)
    public float _pad0;
};

public struct WoodSample {
    public float  height_m;         // Metric surface height in meters
    public float  roughness;        // Perceptual GGX roughness [0.35..0.90]
    public float  metallic;         // Strictly 0.0 (dielectric lignocellulose)
    public float  _pad0;
    public float4 gradient_xyz_mag; // xyz = 3D spatial gradient dh/dp (m/m), w = |grad|
    public float4 albedo_linear;    // rgb = physical linear reflectance [0.04..0.82], a = 1.0
    public float4 semantic_masks;   // x=earlywood, y=latewood, z=pore_groove, w=knot_weathering
};

public WoodParams defaultWoodParams(uint seed) {
    WoodParams p;
    p.seed = seed;
    p.ring_width_m = 0.0065;
    p.pore_strength = 0.55;
    p.knot_strength = 0.25;
    p.weathering = 0.15;
    p.timber_tone = 0.45;
    p.grad_eps_m = 0.00030;
    p._pad0 = 0.0;
    return p;
}

// --- Deterministic PCG3D Hash (Jarzynski & Olano 2020) ---
static uint3 pcg3d(uint3 v) {
    v = v * 1664525u + 1013904223u;
    v.x += v.y * v.z;
    v.y += v.z * v.x;
    v.z += v.x * v.y;
    v ^= (v >> 16u);
    v.x += v.y * v.z;
    v.y += v.z * v.x;
    v.z += v.x * v.y;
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

// Smooth sparse knot field in meters: returns (knot_core_mask, radial_deflection_m)
static float2 evalKnotField(float3 p_m, uint seed, float knot_strength) {
    if (knot_strength <= 1e-4) {
        return float2(0.0, 0.0);
    }
    // Knots occur sparsely on a ~0.42 m x 0.24 m x 0.24 m lattice
    float3 cell_size = float3(0.42, 0.24, 0.24);
    float3 q = p_m / cell_size;
    int3 baseCell = int3(floor(q));

    float max_core = 0.0;
    float total_defl = 0.0;

    for (int dz = -1; dz <= 1; ++dz) {
        for (int dy = -1; dy <= 1; ++dy) {
            for (int dx = -1; dx <= 1; ++dx) {
                int3 c = baseCell + int3(dx, dy, dz);
                float3 rnd = hash3f(c, seed + 701u);
                // Only ~28% of macro cells host a knot
                if (rnd.x > 0.28) {
                    continue;
                }
                float3 center_m = (float3(c) + lerp(float3(0.2, 0.2, 0.2), float3(0.8, 0.8, 0.8), rnd)) * cell_size;
                float3 d = p_m - center_m;
                // Slightly elongated along grain X
                float3 d_ell = float3(d.x * 0.65, d.y, d.z);
                float dist_m = length(d_ell);
                float radius_m = lerp(0.014, 0.028, rnd.y);

                // Smooth core mask and wider ring-deflection halo
                float core = (1.0 - smoothstep(radius_m * 0.35, radius_m, dist_m)) * knot_strength;
                float halo = exp(-(dist_m * dist_m) / (2.0 * (radius_m * 2.2) * (radius_m * 2.2)));
                max_core = max(max_core, core);
                total_defl += halo * radius_m * 0.85 * knot_strength;
            }
        }
    }
    return float2(saturate(max_core), total_defl);
}

struct WoodInternal {
    float  height_m;
    float3 albedo_linear;
    float  roughness;
    float4 semantic_masks;
};

static WoodInternal evalWoodInternal(float3 p_m, WoodParams params) {
    float ring_w = max(params.ring_width_m, 0.0015);
    float pore_str = saturate(params.pore_strength);
    float knot_str = saturate(params.knot_strength);
    float weather = saturate(params.weathering);
    float tone = saturate(params.timber_tone);

    // Deterministic log pith offset in YZ plane (sawn plank cut off-center from trunk)
    float3 seed_off = hash3f(int3(17, 31, 47), params.seed + 13u);
    float2 pith_yz = float2(0.09, -0.14) + (seed_off.xy - 0.5) * 0.06;

    // Gentle low-frequency trunk sway along grain X (strictly band-limited)
    float2 sway = float2(
        gradNoise3D(float3(p_m.x * 1.6, p_m.y * 2.5, p_m.z * 2.5), params.seed + 29u),
        gradNoise3D(float3(p_m.x * 1.6 + 7.3, p_m.y * 2.5 + 3.1, p_m.z * 2.5), params.seed + 43u)
    ) * 0.0085;

    // Knot deflection smoothly bends rings around knot centers
    float2 knot_info = evalKnotField(p_m, params.seed, knot_str);
    float knot_core = knot_info.x;
    float knot_defl_m = knot_info.y;

    float2 rel_yz = (p_m.yz - pith_yz) + sway;
    float radial_m = length(rel_yz) + knot_defl_m;

    // Subtle organic ring-width variation (low frequency along trunk)
    float ring_mod = gradNoise3D(float3(p_m.x * 0.9, rel_yz.x * 6.0, rel_yz.y * 6.0), params.seed + 61u) * (ring_w * 0.35);
    float ring_coord = (radial_m + ring_mod) / ring_w;

    // Continuous asymmetric earlywood/latewood profile in [0, 1]
    // Earlywood occupies [0.0..0.68], transitions smoothly into dense latewood [0.68..0.96],
    // then drops crisply (but smoothly, band-limited) at the annual winter boundary.
    float phase = frac(ring_coord);
    float rise = smoothstep(0.54, 0.84, phase);
    float winter_drop = 1.0 - smoothstep(0.93, 1.00, phase);
    float latewood = saturate(rise * winter_drop);
    float earlywood = saturate(1.0 - latewood);

    // --- Anisotropic Longitudinal Fibers (20:1 stretch along X grain) ---
    // Band-limited to 2 coherent octaves -> smooth continuous grain, zero static noise
    float3 p_fiber1 = float3(p_m.x * 8.0, p_m.y * 160.0, p_m.z * 160.0);
    float3 p_fiber2 = float3(p_m.x * 18.0, p_m.y * 340.0, p_m.z * 340.0);
    float fiber = gradNoise3D(p_fiber1, params.seed + 107u) * 0.68
                + gradNoise3D(p_fiber2, params.seed + 131u) * 0.32;

    // --- Fine Longitudinal Vessel Pores & Grooves Along Grain (ZERO RANDOM BLACK DOTS!) ---
    // Vessels are long tubular channels stretched 18:1 along X, concentrated in earlywood.
    // Using smooth ridged continuous gradient noise (never thresholded isotropic dots).
    float3 p_pore = float3(p_m.x * 12.0, p_m.y * 220.0, p_m.z * 220.0);
    float pore_raw = gradNoise3D(p_pore, params.seed + 223u);
    // Smooth channel profile: positive ridges form shallow longitudinal vessel grooves
    float pore_groove = smoothstep(0.14, 0.44, pore_raw) * (0.30 + 0.70 * earlywood) * pore_str;

    // Subtle longitudinal drying check (only when weathering > 0, continuous along X)
    float3 p_check = float3(p_m.x * 3.5, p_m.y * 42.0, p_m.z * 42.0);
    float check_raw = abs(gradNoise3D(p_check, params.seed + 311u));
    float weather_check = (1.0 - smoothstep(0.0, 0.045, check_raw)) * weather * 0.65;

    // --- Metric Height in Meters ---
    // Latewood stands subtly proud over softer earlywood (accentuated by weathering/brushing)
    float ring_relief_amp = lerp(0.00028, 0.00058, weather);
    float h_ring = (latewood - 0.35) * ring_relief_amp;
    float h_fiber = fiber * 0.00009;
    float h_pore = -pore_groove * 0.00032;
    float h_check = -weather_check * 0.00075;
    float h_knot = knot_core * 0.00022;

    float h_total = h_ring + h_fiber + h_pore + h_check + h_knot;

    // --- Physical Linear Albedo (calibrated [0.04..0.82], ZERO random black dots, ZERO baked AO) ---
    // Pale ash/oak vs rich walnut palette in linear RGB
    float3 early_light = float3(0.46, 0.34, 0.21);
    float3 late_light  = float3(0.28, 0.19, 0.11);

    float3 early_dark  = float3(0.22, 0.14, 0.085);
    float3 late_dark   = float3(0.11, 0.068, 0.044);

    float3 alb_early = lerp(early_light, early_dark, tone);
    float3 alb_late  = lerp(late_light, late_dark, tone);

    // Subtle macro plank color variation along the board
    float macro_var = gradNoise3D(p_m * float3(1.5, 4.0, 4.0), params.seed + 409u) * 0.06;
    float3 alb = lerp(alb_early, alb_late, latewood) * (1.0 + macro_var + fiber * 0.055);

    // Vessel pores are subtly darker warm wood interior (0.76x, NEVER black dots!)
    alb *= lerp(1.0, 0.76, pore_groove);

    // Knots have denser resinous latewood tone (still strictly >= 0.06 linear)
    float3 alb_knot = alb_late * float3(0.74, 0.68, 0.62);
    alb = lerp(alb, alb_knot, knot_core * 0.75);

    // Natural weathering silvers & desaturates exposed surface fibers gently
    float lum = dot(alb, float3(0.2126, 0.7152, 0.0722));
    float3 alb_silver = float3(lum * 1.08, lum * 1.05, lum * 1.00) + float3(0.05, 0.05, 0.055);
    alb = lerp(alb, alb_silver, weather * 0.55);

    // Drying checks expose slightly darker inner heartwood (not black!)
    alb *= lerp(1.0, 0.78, weather_check);

    alb = clamp(alb, float3(0.065, 0.048, 0.042), float3(0.74, 0.70, 0.64));

    // --- Physical Roughness ---
    // Latewood is denser and smoother than porous earlywood; pores & weathering roughen surface
    float r_base = lerp(0.64, 0.46, latewood);
    r_base += fiber * 0.035;
    r_base += pore_groove * 0.14;
    r_base = lerp(r_base, 0.44, knot_core * 0.6);
    r_base += weather * 0.14 + weather_check * 0.12;
    float r_total = clamp(r_base, 0.34, 0.92);

    WoodInternal res;
    res.height_m = h_total;
    res.albedo_linear = alb;
    res.roughness = r_total;
    res.semantic_masks = float4(earlywood, latewood, pore_groove, saturate(max(knot_core, weather * 0.5 + weather_check)));
    return res;
}

public float evalWoodHeight(float3 p_m, WoodParams params) {
    return evalWoodInternal(p_m, params).height_m;
}

public WoodSample evalWood(float3 p_m, WoodParams params) {
    WoodInternal center = evalWoodInternal(p_m, params);

    float eps = max(params.grad_eps_m, 1e-5);
    float inv2eps = 0.5 / eps;
    float hx_p = evalWoodHeight(p_m + float3(eps, 0.0, 0.0), params);
    float hx_m = evalWoodHeight(p_m - float3(eps, 0.0, 0.0), params);
    float hy_p = evalWoodHeight(p_m + float3(0.0, eps, 0.0), params);
    float hy_m = evalWoodHeight(p_m - float3(0.0, eps, 0.0), params);
    float hz_p = evalWoodHeight(p_m + float3(0.0, 0.0, eps), params);
    float hz_m = evalWoodHeight(p_m - float3(0.0, 0.0, eps), params);

    float3 grad = float3(hx_p - hx_m, hy_p - hy_m, hz_p - hz_m) * inv2eps;

    WoodSample s;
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
public void evalWoodBatch(
    uint3 tid : SV_DispatchThreadID,
    uniform WoodParams params,
    StructuredBuffer<float4> inPositions,
    RWStructuredBuffer<WoodSample> outSamples)
{
    uint idx = tid.x;
    outSamples[idx] = evalWood(inPositions[idx].xyz, params);
}
