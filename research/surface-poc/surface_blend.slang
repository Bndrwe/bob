// Aethera Procedural Material Surface Research — AAA Physical Surface Blending
// Height-Driven Blending + World Masks + Contact Rim + Mikkelsen Edge Gradient
// Compatible with Arena F_v2 2048x2048x11-mip GPU cache and surface_gradient.slang.
// Targets: Metal MSL (macOS), Vulkan SPIR-V, D3D12 HLSL SM 6.0 (Windows).
// License: MIT (clean-room implementation). Zero external textures.

module surface_blend;

import surface_gradient;

public static const float SB_EPS = 1e-6f;

// Unified per-pixel material sample compatible with Arena F_v2 2048px cache lookups.
public struct BlendMatSample {
    public float3 albedo;      // Linear RGB [0.02..0.95]
    public float  roughness;   // Perceptual roughness [0.04..1.0]
    public float  metallic;    // [0..1]
    public float  height01;    // Normalized relief height [0..1]
    public float  cavity;      // Concavity / crevice mask [0..1]
    public float  ao;          // Micro ambient occlusion [0..1]
    public float3 sg_world;    // Tangent-plane Mikkelsen surface gradient (world space)
    public float  _pad0;
};

// Geometric and spatial context for world-driven physical masking.
public struct BlendContext {
    public float3 pos_world;       // World position in meters
    public float3 normal_geo;      // Geometric unit normal (Y-up)
    public float  base_height01;   // Base material A normalized height [0..1]
    public float  base_cavity;     // Base material A cavity / mortar / cleft mask [0..1]
    public float  base_curvature;  // Signed curvature [-1..1] (<0 concave, >0 convex)
    public float  paint_mask;      // Macro artist / vertex / biome control mask [0..1]
    public uint   seed;            // Deterministic 32-bit seed
    public float  _pad0;
};

// World mask parameters (slope, cavity, height/moisture gradient, domain-warped noise).
public struct BlendMaskParams {
    public float slope_min;        // N_geo.y lower threshold
    public float slope_max;        // N_geo.y upper threshold
    public float slope_weight;     // [0..1] weight of slope gating (0 = disabled)
    public float cavity_weight;    // [0..1] preference for concave crevices / mortar joints
    public float cavity_power;     // Shaping exponent for cavity accumulation
    public float height_min_m;     // World Y start (m); height_min_m > height_max_m inverts (bottom-up)
    public float height_max_m;     // World Y end (m)
    public float height_weight;    // [0..1] weight of world height / moisture gradient
    public float noise_scale_m;    // Macro organic noise feature size in meters
    public float noise_warp_amp;   // Domain warp amplitude in meters
    public float noise_weight;     // [0..1] organic breakup strength
    public float paint_weight;     // [0..1] weight of ctx.paint_mask
    public float bias;             // Coverage offset [-1..1]
    public float contrast;         // Height-blend contrast [0.02..0.08]
    public float _pad0;
    public float _pad1;
};

// Transition rim, physical thickness step, contact AO, and porosity darkening.
public struct ContactRimParams {
    public float step_height_m;          // Physical thickness step of upper material B (m)
    public float step_normal_strength;   // Edge step surface-gradient normal scale
    public float contact_ao_strength;    // [0..0.75] micro-shadow occlusion where B meets A
    public float rim_width;              // Transition rim width [0.05..0.50]
    public float porosity_darkening;     // Albedo mult on damp A [0.58..0.72] (1.0 = off)
    public float porosity_rough_drop;    // Roughness drop on damp A [0..0.45]
    public float porosity_band_width;    // Capillary moisture band width [0..0.60]
    public float lip_chalk_strength;     // [0..0.5] bright broken-edge mineral highlight on B rim
};

public struct WorldMaskResult {
    public float  mask;            // Combined physical control mask [0..1]
    public float  slope_factor;    // [0..1]
    public float  cavity_factor;   // [0..1]
    public float  height_factor;   // [0..1]
    public float  noise_val;       // [0..1]
    public float3 grad_noise_3d;   // Spatial gradient of organic noise
};

public struct ContactRimResult {
    public float edge_band;        // Symmetric transition band [0..1], peaks at wB=0.5
    public float outer_shadow;     // Asymmetric band on A side [0..1] for contact AO
    public float inner_lip;        // Asymmetric band on B side [0..1] for broken rim highlight
    public float step_delta_h;     // Added physical height step in meters
    public float contact_ao;       // Multiplicative micro-AO [0.25..1.0]
    public float porosity_wet;     // Capillary dampness mask on A side [0..1]
    public float albedo_mult;      // Porosity darkening multiplier [0.58..1.0]
    public float roughness_mult;   // Porosity roughness multiplier [0.50..1.0]
};

public struct BlendResult {
    public float3 albedo;          // Physically blended linear albedo
    public float  roughness;       // Physically blended roughness
    public float  metallic;        // Physically blended metallic
    public float  height01;        // Blended normalized height [0..1]
    public float  ao;              // Combined micro AO * contact AO
    public float  weight_b;        // Final height-driven blend weight [0..1]
    public float  contact_ao;      // Transition contact AO [0.25..1.0]
    public float  porosity_wet;    // Porosity moisture mask [0..1]
    public float3 sg_world;        // Combined Mikkelsen surface gradient (world space)
    public float  edge_lip;        // Exposed upper-material rim mask [0..1]
    public float3 normal_world;    // Resolved unit shading normal (anti-inversion guaranteed)
    public float  _pad0;
};

public BlendMaskParams sb_default_mask_params() {
    BlendMaskParams p;
    p.slope_min = 0.45f; p.slope_max = 0.85f; p.slope_weight = 0.0f;
    p.cavity_weight = 0.25f; p.cavity_power = 1.35f;
    p.height_min_m = 0.0f; p.height_max_m = 1.0f; p.height_weight = 0.0f;
    p.noise_scale_m = 0.32f; p.noise_warp_amp = 0.075f; p.noise_weight = 0.65f;
    p.paint_weight = 0.35f; p.bias = 0.0f; p.contrast = 0.045f;
    p._pad0 = 0.0f; p._pad1 = 0.0f;
    return p;
}

public ContactRimParams sb_default_rim_params() {
    ContactRimParams r;
    r.step_height_m = 0.0055f; r.step_normal_strength = 0.85f;
    r.contact_ao_strength = 0.48f; r.rim_width = 0.22f;
    r.porosity_darkening = 1.0f; r.porosity_rough_drop = 0.0f;
    r.porosity_band_width = 0.0f; r.lip_chalk_strength = 0.18f;
    return r;
}

// --- Deterministic C2 Quintic 3D Noise + Analytical Gradient ---

static uint sb_pcg(uint v) {
    uint s = v * 747796405u + 2891336453u;
    uint w = ((s >> ((s >> 28u) + 4u)) ^ s) * 277803737u;
    return (w >> 22u) ^ w;
}

static float sb_hash31(int3 p, uint seed) {
    uint h = sb_pcg(asuint(p.x) ^ sb_pcg(asuint(p.y) ^ sb_pcg(asuint(p.z) ^ seed)));
    return float(h & 0x00FFFFFFu) * (1.0f / 16777216.0f);
}

static float4 sb_vnoise3d_grad(float3 p, uint seed) {
    float3 i = floor(p);
    float3 f = p - i;
    int3 ci = int3(int(i.x), int(i.y), int(i.z));
    float3 u  = f * f * f * (f * (f * 6.0f - 15.0f) + 10.0f);
    float3 du = 30.0f * f * f * (f * (f - 2.0f) + 1.0f);

    uint hz0 = sb_pcg(asuint(ci.z) ^ seed), hz1 = sb_pcg(asuint(ci.z + 1) ^ seed);
    uint hy00 = sb_pcg(asuint(ci.y) ^ hz0), hy10 = sb_pcg(asuint(ci.y + 1) ^ hz0);
    uint hy01 = sb_pcg(asuint(ci.y) ^ hz1), hy11 = sb_pcg(asuint(ci.y + 1) ^ hz1);
    uint ux0 = asuint(ci.x), ux1 = asuint(ci.x + 1);
    const float inv24 = 1.0f / 16777216.0f;

    float a = float(sb_pcg(ux0 ^ hy00) & 0x00FFFFFFu) * inv24, b = float(sb_pcg(ux1 ^ hy00) & 0x00FFFFFFu) * inv24;
    float c = float(sb_pcg(ux0 ^ hy10) & 0x00FFFFFFu) * inv24, d = float(sb_pcg(ux1 ^ hy10) & 0x00FFFFFFu) * inv24;
    float e = float(sb_pcg(ux0 ^ hy01) & 0x00FFFFFFu) * inv24, g = float(sb_pcg(ux1 ^ hy01) & 0x00FFFFFFu) * inv24;
    float h = float(sb_pcg(ux0 ^ hy11) & 0x00FFFFFFu) * inv24, k = float(sb_pcg(ux1 ^ hy11) & 0x00FFFFFFu) * inv24;

    float k0 = a, k1 = b - a, k2 = c - a, k3 = e - a;
    float k4 = a - b - c + d, k5 = a - c - e + h, k6 = a - b - e + g;
    float k7 = -a + b + c - d + e - g - h + k;
    float v = k0 + k1 * u.x + k2 * u.y + k3 * u.z
            + k4 * u.x * u.y + k5 * u.y * u.z + k6 * u.z * u.x + k7 * u.x * u.y * u.z;
    float3 grad = du * float3(
        k1 + k4 * u.y + k6 * u.z + k7 * u.y * u.z,
        k2 + k5 * u.z + k4 * u.x + k7 * u.z * u.x,
        k3 + k6 * u.x + k5 * u.y + k7 * u.x * u.y
    );
    return float4(v, grad);
}

static float sb_vnoise3d_val(float3 p, uint seed) {
    float3 i = floor(p);
    float3 f = p - i;
    int3 ci = int3(int(i.x), int(i.y), int(i.z));
    float3 u = f * f * f * (f * (f * 6.0f - 15.0f) + 10.0f);

    uint hz0 = sb_pcg(asuint(ci.z) ^ seed), hz1 = sb_pcg(asuint(ci.z + 1) ^ seed);
    uint hy00 = sb_pcg(asuint(ci.y) ^ hz0), hy10 = sb_pcg(asuint(ci.y + 1) ^ hz0);
    uint hy01 = sb_pcg(asuint(ci.y) ^ hz1), hy11 = sb_pcg(asuint(ci.y + 1) ^ hz1);
    uint ux0 = asuint(ci.x), ux1 = asuint(ci.x + 1);
    const float inv24 = 1.0f / 16777216.0f;

    float a = float(sb_pcg(ux0 ^ hy00) & 0x00FFFFFFu) * inv24, b = float(sb_pcg(ux1 ^ hy00) & 0x00FFFFFFu) * inv24;
    float c = float(sb_pcg(ux0 ^ hy10) & 0x00FFFFFFu) * inv24, d = float(sb_pcg(ux1 ^ hy10) & 0x00FFFFFFu) * inv24;
    float e = float(sb_pcg(ux0 ^ hy01) & 0x00FFFFFFu) * inv24, g = float(sb_pcg(ux1 ^ hy01) & 0x00FFFFFFu) * inv24;
    float h = float(sb_pcg(ux0 ^ hy11) & 0x00FFFFFFu) * inv24, k = float(sb_pcg(ux1 ^ hy11) & 0x00FFFFFFu) * inv24;

    return lerp(lerp(lerp(a, b, u.x), lerp(c, d, u.x), u.y),
                lerp(lerp(e, g, u.x), lerp(h, k, u.x), u.y), u.z);
}

// 2-octave domain-warped organic noise with analytical spatial gradient.
public float4 sb_organic_noise_3d(float3 pos_m, float scale_m, float warp_amp_m, uint seed) {
    float inv_s = 1.0f / max(scale_m, 1e-3f);
    float3 q = pos_m * inv_s;

    float3 warp = float3(0.0f, 0.0f, 0.0f);
    if (warp_amp_m > 1e-5f) {
        float w1 = sb_vnoise3d_val(q * 1.35f + float3(3.1f, 7.4f, 1.9f), seed ^ 0x13579BDFu) - 0.5f;
        float w2 = sb_vnoise3d_val(q * 1.35f + float3(11.7f, 2.3f, 8.6f), seed ^ 0x2468ACE0u) - 0.5f;
        float w3 = sb_vnoise3d_val(q * 1.35f + float3(5.9f, 14.2f, 4.1f), seed ^ 0x9E3779B9u) - 0.5f;
        warp = float3(w1, w2, w3) * (warp_amp_m * inv_s * 2.0f);
    }

    float3 qw = q + warp;
    float4 o1 = sb_vnoise3d_grad(qw, seed ^ 0xA1B2C3D4u);
    float4 o2 = sb_vnoise3d_grad(qw * 2.27f + float3(4.7f, 9.2f, 2.8f), seed ^ 0x5E6F7A8Bu);
    float val = o1.x * 0.66f + o2.x * 0.34f;
    float3 grad = (o1.yzw * 0.66f + o2.yzw * (0.34f * 2.27f)) * inv_s;
    return float4(saturate(val), grad);
}

// --- 1. Height-Driven Physical Blending (sb_height_blend) ---
// Exact endpoint guarantees (m<=0 -> 0, m>=1 -> 1), monotonic in (m, hB, -hA),
// tight contrast (0.02..0.08), zero linear alpha-fade ghosting.

public float sb_height_blend(float hA, float hB, float mask_weight, float contrast) {
    float m = saturate(mask_weight);
    if (m <= 1e-6f) return 0.0f;
    if (m >= 1.0f - 1e-6f) return 1.0f;

    float c = clamp(contrast, 0.005f, 0.25f);
    float t = lerp(-0.5f - c, 0.5f + c, m) + 0.5f * (saturate(hB) - saturate(hA));
    return smoothstep(-c, c, t);
}

public float sb_height_blend_metric(
    float hA_m, float2 boundsA_m,
    float hB_m, float2 boundsB_m,
    float mask_weight, float contrast
) {
    float hA = saturate((hA_m - boundsA_m.x) / max(boundsA_m.y - boundsA_m.x, 1e-5f));
    float hB = saturate((hB_m - boundsB_m.x) / max(boundsB_m.y - boundsB_m.x, 1e-5f));
    return sb_height_blend(hA, hB, mask_weight, contrast);
}

public float sb_cavity_from_height(float h_center, float h_px, float h_nx, float h_py, float h_ny, float strength) {
    float lap = 0.25f * (h_px + h_nx + h_py + h_ny) - h_center;
    return saturate(lap * max(strength, 0.0f));
}

// --- 2. Physical World Masks (sb_world_mask) ---

public WorldMaskResult sb_world_mask(BlendContext ctx, BlendMaskParams p) {
    WorldMaskResult r;
    float3 Nn = sg_safe_normalize(ctx.normal_geo, float3(0.0f, 1.0f, 0.0f));

    float s_lo = min(p.slope_min, p.slope_max - 1e-4f);
    float s_hi = max(p.slope_max, s_lo + 1e-4f);
    r.slope_factor = smoothstep(s_lo, s_hi, Nn.y);

    float concav = saturate(ctx.base_cavity + max(-ctx.base_curvature, 0.0f) * 0.65f + (1.0f - saturate(ctx.base_height01)) * 0.25f);
    r.cavity_factor = (concav <= 1e-6f) ? 0.0f : exp2(log2(max(concav, 1e-6f)) * max(p.cavity_power, 0.25f));

    float h_span = p.height_max_m - p.height_min_m;
    if (abs(h_span) > 1e-5f) {
        float u = saturate((ctx.pos_world.y - p.height_min_m) / h_span);
        r.height_factor = u * u * (3.0f - 2.0f * u);
    } else {
        r.height_factor = 0.5f;
    }

    float4 n4 = sb_organic_noise_3d(ctx.pos_world, p.noise_scale_m, p.noise_warp_amp, ctx.seed);
    r.noise_val = n4.x;
    r.grad_noise_3d = n4.yzw;

    float w_sum = 0.0f, acc = 0.0f;
    float wp = max(p.paint_weight, 0.0f);
    if (wp > 0.0f) { acc += saturate(ctx.paint_mask) * wp; w_sum += wp; }
    float wn = max(p.noise_weight, 0.0f);
    if (wn > 0.0f) { acc += r.noise_val * wn; w_sum += wn; }
    float wh = max(p.height_weight, 0.0f);
    if (wh > 0.0f) { acc += r.height_factor * wh; w_sum += wh; }

    float base_m = (w_sum > SB_EPS) ? (acc / w_sum) : 0.5f;
    base_m = saturate(base_m + (r.cavity_factor - 0.35f) * max(p.cavity_weight, 0.0f) * 0.65f + p.bias);
    r.mask = saturate(base_m * lerp(1.0f, r.slope_factor, saturate(p.slope_weight)));
    return r;
}

// --- 3. Transition Rim / Contact Band (sb_contact_rim) ---

public ContactRimResult sb_contact_rim(float wB, float mask_raw, ContactRimParams rp) {
    ContactRimResult o;
    float w = saturate(wB);
    float rw = clamp(rp.rim_width, 0.04f, 0.50f);

    float eb_base = saturate(4.0f * w * (1.0f - w));
    o.edge_band = (eb_base <= 1e-6f) ? 0.0f : exp2(log2(max(eb_base, 1e-6f)) / max(rw * 4.0f, 0.25f));

    float outer = smoothstep(0.01f, 0.18f, w) * (1.0f - smoothstep(0.28f, 0.62f, w));
    float prox  = smoothstep(0.5f - rw, 0.5f, mask_raw) * (1.0f - smoothstep(0.45f, 0.72f, w));
    o.outer_shadow = saturate(max(outer, prox * 0.55f));

    float inner_w = smoothstep(0.42f, 0.72f, w) * (1.0f - smoothstep(0.78f, 0.98f, w));
    float inner_m = smoothstep(0.48f, 0.52f, mask_raw) * (1.0f - smoothstep(0.52f, 0.52f + rw * 0.40f, mask_raw)) * smoothstep(0.35f, 0.75f, w);
    o.inner_lip = saturate(max(inner_w, inner_m * 0.85f));

    o.step_delta_h = smoothstep(0.15f, 0.85f, w) * max(rp.step_height_m, 0.0f);
    o.contact_ao   = 1.0f - o.outer_shadow * clamp(rp.contact_ao_strength, 0.0f, 0.75f);

    float pbw = clamp(rp.porosity_band_width, 0.0f, 0.65f);
    float dark_target = clamp(rp.porosity_darkening, 0.58f, 1.0f);
    if (pbw > 1e-4f && (dark_target < 0.999f || rp.porosity_rough_drop > 1e-4f)) {
        float damp_lead = smoothstep(max(0.5f - pbw, 0.0f), 0.52f, mask_raw) * (1.0f - w * 0.85f);
        o.porosity_wet   = saturate(max(damp_lead, o.outer_shadow * 0.75f));
        o.albedo_mult    = lerp(1.0f, dark_target, o.porosity_wet);
        o.roughness_mult = lerp(1.0f, 1.0f - clamp(rp.porosity_rough_drop, 0.0f, 0.45f), o.porosity_wet);
    } else {
        o.porosity_wet = 0.0f; o.albedo_mult = 1.0f; o.roughness_mult = 1.0f;
    }
    return o;
}

// --- 4. Mikkelsen Surface Gradient Edge Blending (sb_blend_surface_grad) ---

public float3 sb_blend_surface_grad(
    float3 N_geo,
    float3 sg_a,
    float3 sg_b,
    float  wB,
    float3 grad_wB_3d,
    float  step_slope_scale
) {
    float3 Ng = sg_safe_normalize(N_geo, float3(0.0f, 1.0f, 0.0f));
    float3 sg_base = sg_blend_lerp(sg_from_3d_grad(Ng, sg_a), sg_from_3d_grad(Ng, sg_b), saturate(wB));

    float3 g_edge = sg_from_3d_grad(Ng, grad_wB_3d * step_slope_scale);
    float edge_len2 = dot(g_edge, g_edge);
    const float max_edge_g = 2.6f;
    if (edge_len2 > max_edge_g * max_edge_g) {
        g_edge *= max_edge_g * rsqrt(max(edge_len2, 1e-12f));
    }
    return sg_combine2(sg_base, 1.0f, g_edge, 1.0f);
}

// --- 5. Complete AAA 2-Material Physical Blend (Arena F_v2 Cache Compatible) ---

public BlendResult sb_blend_materials_with_mask(
    BlendMatSample   matA,
    BlendMatSample   matB,
    BlendContext     ctx,
    WorldMaskResult  wm,
    BlendMaskParams  mp,
    ContactRimParams rp,
    float3 grad_wB_world,
    float3 view_dir_world
) {
    float wB = sb_height_blend(matA.height01, matB.height01, wm.mask, mp.contrast);
    ContactRimResult rim = sb_contact_rim(wB, wm.mask, rp);

    float3 albA = clamp(matA.albedo * rim.albedo_mult, float3(0.02f), float3(0.95f));
    float  rghA = clamp(matA.roughness * rim.roughness_mult, 0.04f, 0.98f);

    float3 lip_col = clamp(matB.albedo * 1.18f + float3(0.04f, 0.038f, 0.032f), float3(0.04f), float3(0.88f));
    float3 albB = lerp(matB.albedo, lip_col, rim.inner_lip * clamp(rp.lip_chalk_strength, 0.0f, 0.5f));
    float  rghB = clamp(matB.roughness + rim.inner_lip * 0.05f, 0.04f, 0.98f);

    BlendResult out_r;
    out_r.albedo       = clamp(lerp(albA, albB, wB), float3(0.02f), float3(0.95f));
    out_r.roughness    = clamp(lerp(rghA, rghB, wB), 0.04f, 0.98f);
    out_r.metallic     = saturate(lerp(matA.metallic, matB.metallic, wB));
    out_r.height01     = saturate(lerp(matA.height01, matB.height01, wB) + rim.step_delta_h * 12.0f);
    out_r.ao           = saturate(lerp(matA.ao, matB.ao, wB) * rim.contact_ao);
    out_r.weight_b     = wB;
    out_r.contact_ao   = rim.contact_ao;
    out_r.porosity_wet = rim.porosity_wet;
    out_r.edge_lip     = rim.inner_lip;

    float step_scale = rp.step_height_m * rp.step_normal_strength * 45.0f;
    out_r.sg_world     = sb_blend_surface_grad(ctx.normal_geo, matA.sg_world, matB.sg_world, wB, grad_wB_world, step_scale);
    out_r.normal_world = sg_resolve_normal(ctx.normal_geo, view_dir_world, out_r.sg_world, 1.0f);
    out_r._pad0        = 0.0f;
    return out_r;
}

public BlendResult sb_blend_materials(
    BlendMatSample matA, BlendMatSample matB, BlendContext ctx,
    BlendMaskParams mp, ContactRimParams rp,
    float3 grad_wB_world, float3 view_dir_world
) {
    WorldMaskResult wm = sb_world_mask(ctx, mp);
    return sb_blend_materials_with_mask(matA, matB, ctx, wm, mp, rp, grad_wB_world, view_dir_world);
}

// --- Compute Entry Point for Cross-Target Compilation & Automated Verification ---

public struct SurfaceBlendTestInput {
    public BlendMatSample matA;
    public BlendMatSample matB;
    public BlendContext   ctx;
    public float3         grad_wB_world;
    public float          _pad0;
    public float3         view_dir_world;
    public float          _pad1;
};

[shader("compute")]
[numthreads(1, 1, 1)]
public void evalSurfaceBlendBatch(
    uint3 tid : SV_DispatchThreadID,
    uniform BlendMaskParams mp,
    uniform ContactRimParams rp,
    StructuredBuffer<SurfaceBlendTestInput> inItems,
    RWStructuredBuffer<BlendResult> outResults
) {
    uint idx = tid.x;
    SurfaceBlendTestInput it = inItems[idx];
    outResults[idx] = sb_blend_materials(it.matA, it.matB, it.ctx, mp, rp, it.grad_wB_world, it.view_dir_world);
}
