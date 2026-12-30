// Aethera Procedural Material Surface Research — Universal AAA Surface Wetness & Puddles
// Physical Weather/Moisture Modifier applied over ANY dry F_v2 2048px material:
//   - Porosity-driven albedo darkening (0.48-0.68x for porous soil/plaster/brick; less on dense stone)
//     and progressive thin-film moisture roughness reduction before standing water forms.
//   - Gravity-gated puddle accumulation: pools ONLY in low relief cavities (height < puddle_level)
//     on near-horizontal surfaces (N_geo.y > slope_puddle_min, default 0.88); vertical walls drain.
//   - Inside puddles: gravity-leveled horizontal normal (0,1,0) + optional rain/wind micro-ripples,
//     mirror-like dielectric roughness [0.04..0.12], Beer-Lambert shallow depth absorption over
//     the underlying wet material albedo, and physical water IOR (1.333 -> F0 = 0.020).
//   - Exact identity invariant: wetness == 0 && puddle_level == 0 preserves dry material bit-for-bit.
// Targets: Metal MSL (macOS), Vulkan SPIR-V, D3D12 HLSL SM 6.0 (Windows), CPU sharedlib.
// License: MIT / Apache-2.0. Zero external textures.

module surface_wetness;

public static const float SW_EPS = 1e-6f;
public static const float SW_TAU = 6.28318530717958647692f;

public struct WetnessParams {
    public float wetness;          // [0..1] surface soak / rain film intensity
    public float puddle_level;     // [0..1] normalized water level in surface relief [0..1]
    public float porosity;         // [0..1] material porosity (dirt=0.88, brick=0.72, stone=0.45)
    public float water_ior;        // refractive index of water (default 1.333 -> F0=0.020)
    public float rain_time;        // seconds for optional animated raindrop ripples
    public float ripple_strength;  // [0..1] rain/wind normal perturbation inside puddles
    public float slope_puddle_min; // minimum N_geo.y for water pooling (default 0.88)
    public float height_span_mm;   // material relief height span in mm (default 15.0)
};

public struct WetnessSample {
    public float3 albedo;          // linear RGB
    public float  roughness;       // perceptual roughness [0.04..1.0]
    public float3 normal_world;    // unit world-space shading normal (Y-up)
    public float  metallic;        // [0..1]
    public float  height01;        // normalized relief height [0..1]
    public float  ao;              // micro ambient occlusion [0..1]
    public float  f0;              // dielectric specular F0 (default 0.04 dry, 0.02 water)
    public float  puddle_mask;     // [0..1] standing rainwater coverage
    public float  wet_margin;      // [0..1] capillary porosity margin around puddles
    public float  water_depth_mm;  // standing water depth in mm
    public float  _pad0;
    public float  _pad1;
};

public WetnessParams defaultWetnessParams() {
    WetnessParams p;
    p.wetness          = 0.75f;
    p.puddle_level     = 0.45f;
    p.porosity         = 0.72f;
    p.water_ior        = 1.333f;
    p.rain_time        = 0.0f;
    p.ripple_strength  = 0.25f;
    p.slope_puddle_min = 0.88f;
    p.height_span_mm   = 15.0f;
    return p;
}

static uint3 sw_pcg3d(uint3 v) {
    v = v * 1664525u + 1013904223u;
    v.x += v.y * v.z; v.y += v.z * v.x; v.z += v.x * v.y;
    v ^= (v >> 16u);
    v.x += v.y * v.z; v.y += v.z * v.x; v.z += v.x * v.y;
    return v;
}

static float3 sw_hash3f(int3 cell, uint seed) {
    uint3 u = uint3(asuint(cell.x), asuint(cell.y), asuint(cell.z));
    u ^= uint3(seed * 0x9E3779B9u, seed * 0x85EBCA6Bu, seed * 0xC2B2AE35u);
    return float3(sw_pcg3d(u)) * (1.0f / 4294967296.0f);
}

static float sw_f0_from_ior(float ior) {
    float n = max(ior, 1.001f);
    float r = (n - 1.0f) / (n + 1.0f);
    return r * r;
}

// Deterministic raindrop rings + subtle capillary breeze gradient (dx, dz) for puddle normals.
static float2 sw_rain_ripple_grad(float2 xz_m, float rain_time, float strength) {
    if (strength <= SW_EPS) return float2(0.0f, 0.0f);

    float2 g_acc = float2(0.0f, 0.0f);
    float cell_m = 0.14f;
    float2 q = xz_m / cell_m;
    int2 base = int2(floor(q));
    float2 fq = frac(q);

    for (int dy = -1; dy <= 1; ++dy) {
        for (int dx = -1; dx <= 1; ++dx) {
            int2 cell = base + int2(dx, dy);
            float3 rnd = sw_hash3f(int3(cell.x, cell.y, 17), 9187u);
            float t = frac(rain_time * 0.72f + rnd.z);
            float2 c = float2(dx, dy) + lerp(float2(0.18f, 0.18f), float2(0.82f, 0.82f), rnd.xy);
            float2 dvec = fq - c;
            float dist2 = dot(dvec, dvec);
            float inv_d = rsqrt(max(dist2, 1e-12f));
            float dist = dist2 * inv_d;
            float ring_r = t * 0.72f;
            float dr = dist - ring_r;
            float env = exp2(-40.39546f * dr * dr) * (1.0f - t) * smoothstep(0.0f, 0.08f, t);
            float wave = cos(dr * 38.0f) * env;
            float2 dir = (dist2 > 1e-8f) ? (dvec * inv_d) : float2(0.0f, 0.0f);
            g_acc += dir * wave;
        }
    }

    // Subtle capillary breeze wave
    float2 breeze = float2(
        cos(xz_m.x * 26.0f + xz_m.y * 11.0f + rain_time * 1.4f),
        sin(xz_m.y * 23.0f - xz_m.x * 13.0f + rain_time * 1.1f)
    ) * 0.08f;

    return (g_acc * 0.022f + breeze * 0.012f) * saturate(strength);
}

// 1. Physical porosity albedo darkening + thin-film moisture roughness drop.
// Returns float4(darkened_albedo.rgb, wet_roughness).
public float4 sw_porosity_darken(float3 albedo, float roughness, float porosity, float wetness) {
    float w = saturate(wetness);
    if (w <= SW_EPS) return float4(albedo, roughness);

    float por = saturate(porosity);
    // Physically porous materials (dirt/plaster/brick) darken strongly (0.48..0.68x); dense stone less.
    float dark_target = lerp(0.76f, 0.48f, por);
    float dark_w      = w * lerp(0.32f, 1.0f, por);
    float3 alb_wet    = albedo * lerp(1.0f, dark_target, dark_w);

    // Thin moisture film fills micro-cavities and lowers roughness progressively before pooling.
    float r_film_min = lerp(0.28f, 0.18f, por);
    float r_target   = min(roughness, lerp(roughness * 0.56f, r_film_min, w * 0.70f));
    float r_wet      = clamp(lerp(roughness, r_target, w * lerp(0.55f, 0.88f, por)), 0.14f, 1.0f);
    return float4(alb_wet, r_wet);
}

// 2. Gravity-gated puddle mask + capillary wet margin band around puddles.
// Returns float2(puddle_mask, wet_margin_mask).
// Vertical/steep surfaces (N_geo.y <= slope_puddle_min) ALWAYS return puddle_mask == 0.0!
public float2 sw_puddle_mask(float height_mm, float3 N_geo, float puddle_level_mm, float slope_puddle_min) {
    float nlen2 = dot(N_geo, N_geo);
    float ny = (nlen2 > 1e-12f) ? (N_geo.y * rsqrt(max(nlen2, 1e-12f))) : 0.0f;
    float smin = clamp(slope_puddle_min, 0.0f, 0.99f);
    if (ny <= smin || puddle_level_mm <= SW_EPS) {
        return float2(0.0f, 0.0f);
    }

    float slope_gate = smoothstep(smin, min(smin + 0.08f, 0.998f), ny);
    float h_rel = height_mm - puddle_level_mm;
    float depth_mm = max(-h_rel, 0.0f);

    // Crisp ~0.35mm liquid meniscus + ~2.4mm capillary wicking margin above the waterline
    float puddle = smoothstep(0.0f, 0.35f, depth_mm) * slope_gate;
    float margin = (1.0f - smoothstep(0.0f, 2.40f, max(h_rel, 0.0f))) * (1.0f - puddle) * slope_gate;
    return float2(saturate(puddle), saturate(margin));
}

// Smooth deterministic 2D world-space macro basin noise in [-1, 1] for organic puddle pooling.
static float sw_macro_basin(float2 xz_m) {
    float2 p = xz_m * 1.25f;
    int2 i = int2(floor(p));
    float2 f = frac(p);
    float2 u = f * f * (3.0f - 2.0f * f);
    float a = sw_hash3f(int3(i.x,     i.y,     7), 4111u).x;
    float b = sw_hash3f(int3(i.x + 1, i.y,     7), 4111u).x;
    float c = sw_hash3f(int3(i.x,     i.y + 1, 7), 4111u).x;
    float d = sw_hash3f(int3(i.x + 1, i.y + 1, 7), 4111u).x;
    return lerp(lerp(a, b, u.x), lerp(c, d, u.x), u.y) * 2.0f - 1.0f;
}

// 3. Universal AAA Wetness & Puddle Modifier for any dry F_v2 surface sample.
public void sw_apply_wetness_puddle(inout WetnessSample s, WetnessParams p, float3 world_pos, float3 N_geo) {
    float w_global = saturate(p.wetness);
    float p_lvl    = saturate(p.puddle_level);

    // Exact identity invariant: dry material preserved bit-for-bit when wetness==0 and puddle_level==0
    if (w_global <= SW_EPS && p_lvl <= SW_EPS) {
        s.puddle_mask    = 0.0f;
        s.wet_margin     = 0.0f;
        s.water_depth_mm = 0.0f;
        return;
    }

    float span_mm  = max(p.height_span_mm, 1.0f);
    float h_mm     = saturate(s.height01) * span_mm;
    float basin    = sw_macro_basin(world_pos.xz);
    float lvl_mm   = max(p_lvl * span_mm * clamp(0.82f + basin * 0.68f, 0.0f, 1.48f), 0.0f);
    float2 pm      = sw_puddle_mask(h_mm, N_geo, lvl_mm, p.slope_puddle_min);
    float puddle   = pm.x;
    float margin   = pm.y;
    float depth_mm = max(lvl_mm - h_mm, 0.0f) * step(SW_EPS, puddle);

    // Capillary wicking around puddles boosts local wetness even when global rain wetness is moderate
    float w_local = saturate(max(w_global, margin * 0.96f));
    float4 damp = sw_porosity_darken(s.albedo, s.roughness, p.porosity, w_local);
    float3 alb_damp = damp.rgb;
    float  r_damp   = damp.a;

    // Gravity-leveled water normal (0, 1, 0) + optional rain/wind micro-ripples (fast-math safe rsqrt)
    float2 rgrad = sw_rain_ripple_grad(world_pos.xz, p.rain_time, p.ripple_strength * smoothstep(0.0f, 0.8f, depth_mm));
    float rg2 = dot(rgrad, rgrad);
    float3 n_water = float3(-rgrad.x, 1.0f, -rgrad.y) * rsqrt(max(rg2 + 1.0f, 1e-12f));
    float nb2 = dot(s.normal_world, s.normal_world);
    float3 n_base = (nb2 > 1e-12f) ? (s.normal_world * rsqrt(max(nb2, 1e-12f))) : float3(0.0f, 1.0f, 0.0f);
    float3 n_mix = lerp(n_base, n_water, puddle);
    float nm2 = dot(n_mix, n_mix);
    float3 n_out = (nm2 > 1e-12f) ? (n_mix * rsqrt(max(nm2, 1e-12f))) : float3(0.0f, 1.0f, 0.0f);

    // Mirror-smooth dielectric puddle roughness strictly in [0.04, 0.12]
    float r_puddle = clamp(lerp(0.112f, 0.045f, smoothstep(0.0f, 2.2f, depth_mm)) + sqrt(max(rg2, 0.0f)) * 0.35f, 0.04f, 0.12f);
    float r_out    = lerp(r_damp, r_puddle, puddle);

    // Simplified Beer-Lambert shallow turbid water absorption over the underlying wet material albedo
    float3 trans     = exp2(-depth_mm * float3(0.137056f, 0.180337f, 0.238045f));
    float3 murky_bed = float3(0.015f, 0.014f, 0.012f);
    float3 alb_pud   = lerp(murky_bed, alb_damp * 0.74f, trans);
    float3 alb_out   = lerp(alb_damp, alb_pud, puddle);

    // Open horizontal water reflects unobstructed sky (ao -> 1.0) with physical water F0 (1.333 -> 0.020)
    float f0_water = sw_f0_from_ior(p.water_ior);
    s.albedo         = alb_out;
    s.roughness      = r_out;
    s.normal_world   = n_out;
    s.ao             = lerp(s.ao, 1.0f, puddle);
    s.f0             = lerp(s.f0, f0_water, max(puddle, w_local * 0.35f));
    s.puddle_mask    = puddle;
    s.wet_margin     = margin;
    s.water_depth_mm = depth_mm;
}

// Compute batch entry point for cross-target compilation & CPU verification.
[shader("compute")]
[numthreads(1, 1, 1)]
public void evalSurfaceWetnessBatch(
    uint3 tid : SV_DispatchThreadID,
    uniform WetnessParams params,
    StructuredBuffer<float4> inWorldPos,
    StructuredBuffer<float4> inGeoNormal,
    RWStructuredBuffer<WetnessSample> ioSamples)
{
    uint idx = tid.x;
    WetnessSample s = ioSamples[idx];
    sw_apply_wetness_puddle(s, params, inWorldPos[idx].xyz, inGeoNormal[idx].xyz);
    ioSamples[idx] = s;
}
