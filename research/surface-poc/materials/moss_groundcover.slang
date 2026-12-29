#pragma once
// =============================================================================
// Bob Procedural Material: Velvety Forest Moss Cushions + Charlie Sheen Fuzz (R3)
// License: MIT (clean-room implementation, zero external textures).
// Targets: Metal MSL/AIR (macOS), Vulkan SPIR-V, D3D12 HLSL SM 6.0 (Windows), CPU.
//
// Anatomy (0 PNG, 2048px GPU-baked):
//   - Macro: continuous plump rolling velvet cushions via multi-scale domain-warped
//            fBm + mk_cushion_mounds_tile (ZERO stamped stars, ZERO Voronoi cracks).
//   - Clearings: ~12-14% irregular dark damp humus depressions nestled in natural
//                pillow valleys with soft organic moss-creeping edges.
//   - Micro (2048px): thousands of sub-millimetric soft velvety moss tufts &
//                     plush micro-fibers via exact-periodic integer-rotated octaves
//                     (0.3-0.8mm scale, 0.5-1.1mm soft amplitude, ZERO FFT peaks).
//   - Shading: exported Neubelt & Pettineo Charlie sheen fuzz (`moss_charlie_sheen_fuzz`)
//              blending a luminous golden-green velvet halo on cushion crests against
//              deep emerald-moss bases and soft non-black Root AO.
// =============================================================================

#include "../material_kit.slang"

public struct MossParams {
    public uint seed;
    public float cushion_scale_m, rosette_scale_m, moss_coverage, moisture, tip_dryness, grad_eps_m, _pad0;
};

public struct MossSample {
    public float height_m, roughness, metallic, _pad0;
    public float4 gradient_xyz_mag, albedo_linear, semantic_masks; // x=moss, y=tip, z=litter, w=root_ao
};

public struct MossEcoTraits {
    public float soil_fertility, crevice_growth, root_tint_weight, moisture_bias;
};

public MossEcoTraits defaultMossEcoTraits() {
    MossEcoTraits t = { 0.82f, 0.92f, 0.78f, 0.80f };
    return t;
}

public MossParams defaultMossParams(uint seed) {
    MossParams p = { seed, 0.098f, 0.038f, 0.85f, 0.58f, 0.48f, 0.00028f, 0.0f };
    return p;
}

// -----------------------------------------------------------------------------
// Neubelt & Pettineo (2013) Charlie Sheen Micro-Fiber Velvet Fuzz Distribution
// Computes grazing-angle velvet sheen backscatter for soft bryophyte micro-hairs.
// -----------------------------------------------------------------------------
public float3 moss_charlie_sheen_fuzz(float NdotV, float roughness, float3 tint) {
    float r      = clamp(mk_finite_safe(roughness, 0.86f), 0.12f, 1.0f);
    float alpha  = max(r * r, 0.02f);
    float inv_r  = 1.0f / alpha;
    float cos_t  = saturate(mk_finite_safe(NdotV, 0.5f));
    float sin_t  = sqrt(saturate(1.0f - cos_t * cos_t));

    // Charlie NDF: D(sin_t) = (2 + 1/a) * sin_t^(1/a) / (2 * PI), energy-bounded
    float ndf    = (2.0f + inv_r) * pow(max(sin_t, 1e-4f), inv_r) / (2.0f * MK_PI);
    float vis    = 1.0f / (4.0f * (cos_t + 0.32f));
    float fuzz_w = saturate(ndf * vis * (1.0f - cos_t * 0.62f));
    return max(tint, float3(0.0f)) * fuzz_w;
}

// Exact-periodic integer rotation maps Z^2 -> Z^2 (seamless on [0,1)^2, breaks FFT axes)
static float2 moss_int_rot(float2 uv01, float a, float b) {
    return frac(float2(a * uv01.x + b * uv01.y, -b * uv01.x + a * uv01.y));
}

// Subtle tiny decayed forest humus bits ONLY inside dark damp soil depressions
struct MossLitterEval { float mask, height_mm, tone; };

static MossLitterEval moss_eval_humus_litter(float2 uv01, int2 period, uint seed) {
    int2 per = max(period, int2(4, 4));
    float2 q = frac(uv01) * float2(per);
    int2 base = int2(floor(q));
    float2 fq = q - float2(base);
    MossLitterEval best = { 0.0f, 0.0f, 0.5f };

    for (int dy = -1; dy <= 1; ++dy) {
        for (int dx = -1; dx <= 1; ++dx) {
            int2 cell  = mk_wrap_i2(base + int2(dx, dy), per);
            float2 r0  = mk_hash22(cell, seed);
            float  r1  = mk_hash21(cell, seed + 131u);
            float  r2  = mk_hash21(cell, seed + 257u);
            if (r1 > 0.58f) continue;

            float2 ctr  = float2(float(dx), float(dy)) + lerp(float2(0.18f), float2(0.82f), r0);
            float2 loc  = mk_rot2(fq - ctr, r2 * MK_TAU);
            float  hlen = lerp(0.10f, 0.22f, r1);
            float  cx   = clamp(loc.x, -hlen, hlen);
            float  cy   = (r0.x - 0.5f) * 0.28f * (cx * cx) / max(hlen, 0.1f);
            float  d    = length(float2(max(0.0f, abs(loc.x) - hlen), abs(loc.y - cy)));
            float  rad  = lerp(0.016f, 0.028f, r0.y);
            if (d < rad) {
                float u = saturate(1.0f - d / rad);
                float m = smoothstep(0.0f, 0.45f, u);
                if (m > best.mask) {
                    best.mask      = m;
                    best.height_mm = sqrt(saturate(1.0f - (1.0f - u) * (1.0f - u))) * 0.55f;
                    best.tone      = r2;
                }
            }
        }
    }
    return best;
}

struct MossCoreOut {
    float  height_mm;
    float3 albedo;
    float  roughness;
    float  ao;
    float  cavity;
    float  porosity;
    float4 semantic_masks; // x=moss_mat, y=velvet_tip, z=humus_litter, w=root_ao_cavity
};

static MossCoreOut moss_eval_core(
    float2 uv01,
    float  z_phase,
    uint   seed,
    float  coverage,
    float  moisture,
    float  tip_dryness,
    float  wear,
    float  dust
) {
    float2 uv    = frac(uv01 + float2(z_phase * 0.37f, -z_phase * 0.29f));
    float  cov   = saturate(coverage);
    float  moist = saturate(moisture);
    float  dry_t = saturate(tip_dryness);

    // -------------------------------------------------------------------------
    // 1. Macro: Plump Rolling Velvet Moss Cushions (ZERO stars, ZERO Voronoi)
    //    Three overlapping Gaussian cushion scales visible in macro closeup.
    // -------------------------------------------------------------------------
    float2 uv_w1 = mk_domain_warp_tile(uv, int2(3, 3), 0.082f, seed + 17u);
    float2 uv_w2 = mk_domain_warp_tile(uv, int2(6, 6), 0.036f, seed + 53u);
    float2 uv_w3 = mk_domain_warp_tile(uv, int2(11, 11), 0.020f, seed + 89u);

    MkCushionResult cush_macro = mk_cushion_mounds_tile(uv_w1, int2(6, 6), seed + 101u);
    MkCushionResult cush_meso  = mk_cushion_mounds_tile(uv_w2, int2(13, 13), seed + 193u);
    MkCushionResult cush_humm  = mk_cushion_mounds_tile(uv_w3, int2(25, 25), seed + 257u);
    float swell = mk_fbm_tile(uv_w1, int2(2, 2), 4, 0.50f, seed + 307u);

    // Plump pillow silhouette: distinct sculpted sunlit domes & lush soft emerald folds
    float p_macro    = pow(saturate(cush_macro.height), 1.35f);
    float p_meso     = pow(saturate(cush_meso.height), 1.25f);
    float pillow_mix = p_macro * 0.48f + p_meso * 0.30f
                     + cush_humm.height * 0.14f + swell * 0.08f;
    float cushion_h  = saturate(smoothstep(0.10f, 0.80f, pillow_mix));
    float dome_crown = smoothstep(0.34f, 0.86f, cushion_h);
    float valley_ao  = saturate((1.0f - cush_macro.valley_ao) * 0.48f
                              + (1.0f - cush_meso.valley_ao) * 0.34f
                              + (1.0f - cushion_h) * 0.28f);

    // -------------------------------------------------------------------------
    // 2. Meso Plush Moss Tufts + 2048px Ultra-Fine Sub-Millimetric Velvet Pile
    //    Integer-rotated warped domains -> crisp plush stipple, ZERO FFT spikes!
    // -------------------------------------------------------------------------
    float2 uv_r1 = moss_int_rot(mk_domain_warp_tile(uv, int2(13, 13), 0.022f, seed + 353u), 2.0f, 1.0f);
    float2 uv_r2 = moss_int_rot(mk_domain_warp_tile(uv, int2(17, 17), 0.018f, seed + 401u), 3.0f, 2.0f);
    float2 uv_r3 = moss_int_rot(mk_domain_warp_tile(uv, int2(23, 23), 0.014f, seed + 449u), 4.0f, 1.0f);

    // Soft rounded micro-clumps (~5-12mm plush moss puff clusters)
    float clump_a = mk_vnoise_tile(uv_r1, int2(37, 41), seed + 503u);
    float clump_b = mk_vnoise_tile(uv_r2, int2(59, 61), seed + 557u);
    float clump_c = mk_vnoise_tile(uv_r3, int2(89, 97), seed + 607u);
    float meso_tuft = saturate(clump_a * 0.44f + clump_b * 0.34f + clump_c * 0.22f);

    // Sub-millimetric plush velvet micro-fibers (~0.4-1.2mm at 2048px)
    // Bright positive-skewed plush tips on soft recessed fiber bases!
    float g1 = mk_vnoise_tile(uv_r1, int2(139, 149), seed + 659u);
    float g2 = mk_vnoise_tile(uv_r2, int2(197, 211), seed + 709u);
    float g3 = mk_vnoise_tile(uv_r3, int2(263, 277), seed + 761u);
    float g4 = mk_vnoise_tile(uv_r1, int2(367, 383), seed + 797u);

    float velvet_raw  = saturate(g1 * 0.34f + g2 * 0.30f + g3 * 0.22f + g4 * 0.14f);
    // Crisp plush micro-fiber tips (each sub-mm fiber catches light softly)
    float velvet_pile = saturate(smoothstep(0.18f, 0.84f, velvet_raw));
    float fiber_tip   = pow(saturate(g2 * 0.50f + g3 * 0.32f + g4 * 0.18f), 1.45f);
    float fuzz_tips   = smoothstep(0.28f, 0.78f, velvet_pile * 0.52f + fiber_tip * 0.48f);

    // -------------------------------------------------------------------------
    // 3. Organic Irregular Humus Clearings (~12-14% dark damp soil in valleys)
    // -------------------------------------------------------------------------
    float clear_macro = mk_fbm_tile(uv_w1, int2(5, 5), 4, 0.52f, seed + 811u);
    float clear_edge  = mk_fbm_tile(uv_w2, int2(17, 19), 3, 0.52f, seed + 863u);
    float mat_field   = clear_macro * 0.44f + cushion_h * 0.44f + clear_edge * 0.12f
                      + (meso_tuft - 0.5f) * 0.08f + (velvet_pile - 0.5f) * 0.04f;
    float thresh      = lerp(0.72f, 0.432f, cov);
    float moss_mask   = smoothstep(thresh - 0.088f, thresh + 0.098f, mat_field);
    float soil_gap    = saturate(1.0f - moss_mask);

    // Crumbly dark damp organic forest humus inside natural valleys
    float humus_clod  = mk_fbm_tile(uv_w2, int2(31, 37), 3, 0.55f, seed + 911u);
    float humus_grit  = mk_vnoise_tile(uv_r1, int2(127, 137), seed + 953u);
    float humus_fine  = mk_vnoise_tile(uv_r2, int2(223, 233), seed + 997u);

    MossLitterEval lit_a = moss_eval_humus_litter(uv, int2(21, 21), seed + 1039u);
    MossLitterEval lit_b = moss_eval_humus_litter(frac(uv + float2(0.31f, 0.47f)), int2(29, 29), seed + 1093u);
    float litter_mask = saturate(max(lit_a.mask, lit_b.mask));
    float litter_h    = max(lit_a.height_mm, lit_b.height_mm);
    float litter_tone = (lit_a.mask >= lit_b.mask) ? lit_a.tone : lit_b.tone;
    float litter_vis  = smoothstep(0.18f, 0.50f, litter_mask) * smoothstep(0.28f, 0.78f, soil_gap);

    // -------------------------------------------------------------------------
    // 4. Metric Height (mm): [-5.4, +7.6] mm
    //    Plump sculptural 3D cushions + crisp sub-mm velvet pile (0.5-1.1mm)!
    // -------------------------------------------------------------------------
    float h_soil = -4.90f + (humus_clod - 0.5f) * 1.90f
                 + (humus_grit - 0.5f) * 0.55f + (humus_fine - 0.5f) * 0.22f;
    float h_moss = -3.85f
                 + cushion_h * 11.40f
                 + (meso_tuft - 0.50f) * 1.25f * (0.42f + 0.58f * cushion_h)
                 + ((g1 - 0.50f) * 0.50f + (g2 - 0.50f) * 0.34f
                  + (g3 - 0.50f) * 0.20f + (g4 - 0.50f) * 0.11f)
                   * (0.52f + 0.48f * dome_crown);
    float h_mm   = clamp(lerp(h_soil, h_moss, moss_mask) + litter_vis * litter_h, -5.8f, 7.8f);

    // -------------------------------------------------------------------------
    // 5. Soft Plush Root AO (deep emerald-moss shadows, NEVER hard black cracks)
    // -------------------------------------------------------------------------
    float moss_root_ao = saturate(valley_ao * 0.62f + (1.0f - meso_tuft) * 0.20f + (1.0f - velvet_pile) * 0.14f);
    float soil_cav     = saturate(0.54f + (1.0f - humus_clod) * 0.30f);
    float cavity_mask  = saturate(lerp(soil_cav, moss_root_ao, moss_mask) * (1.0f - litter_vis * 0.42f));
    float soft_ao      = saturate(lerp(1.0f, 0.20f, cavity_mask));

    // -------------------------------------------------------------------------
    // 6. Photographic Forest Moss Albedo + Charlie Sheen Velvet Halo on Crests
    // -------------------------------------------------------------------------
    float colony_hue = mk_fbm_tile(uv_w1, int2(4, 4), 3, 0.50f, seed + 1151u);
    float dry_patch  = mk_fbm_tile(uv_w1, int2(6, 6), 3, 0.50f, seed + 1201u);

    // Dark damp crumbly forest humus
    float3 alb_soil = lerp(float3(0.015f, 0.011f, 0.008f), float3(0.072f, 0.049f, 0.030f),
                           saturate(humus_clod * 0.78f + (1.0f - moist) * 0.24f));
    alb_soil *= lerp(0.70f, 1.32f, humus_grit);
    alb_soil  = lerp(alb_soil, float3(0.140f, 0.106f, 0.068f), smoothstep(0.55f, 0.88f, humus_fine) * 0.36f);

    // Deep emerald bases -> lush forest olive midtones -> luminous golden-green velvet tips
    float3 moss_base  = float3(0.007f, 0.022f, 0.005f);
    float3 moss_deep  = float3(0.015f, 0.052f, 0.009f);
    float3 moss_olive = float3(0.062f, 0.124f, 0.018f);
    float3 moss_warm  = float3(0.108f, 0.122f, 0.024f);

    float3 moss_core = lerp(moss_deep, moss_olive, saturate(cush_macro.tuft_var * 0.44f + colony_hue * 0.56f));
    moss_core        = lerp(moss_core, moss_warm, smoothstep(0.48f, 0.84f, dry_patch) * (0.32f + 0.18f * wear));

    float elev_t    = saturate(cushion_h * 0.58f + meso_tuft * 0.24f + velvet_pile * 0.18f);
    float3 alb_moss = lerp(moss_base, moss_core, smoothstep(0.12f, 0.72f, elev_t));

    // Luminous sunlit golden-green velvet micro-fiber tips + Charlie Sheen halo
    float  tip_w       = saturate(fuzz_tips * 0.56f + dome_crown * 0.48f) * smoothstep(0.22f, 0.84f, cushion_h);
    float3 tip_col     = lerp(float3(0.205f, 0.275f, 0.044f), float3(0.255f, 0.252f, 0.054f),
                              saturate(dry_t * 0.44f + dry_patch * 0.36f + cush_meso.tuft_var * 0.20f));
    alb_moss           = lerp(alb_moss, tip_col, tip_w * 0.74f);

    // Grazing velvet micro-fiber halo on plump cushion shoulders & crests via Charlie sheen
    float  ndotv_crest = lerp(0.84f, 0.14f, saturate(dome_crown * 0.65f + fuzz_tips * 0.35f));
    float3 sheen_tint  = lerp(float3(0.200f, 0.268f, 0.044f), float3(0.250f, 0.258f, 0.058f), dry_t);
    float3 charlie_vel = moss_charlie_sheen_fuzz(ndotv_crest, 0.84f, sheen_tint);
    alb_moss          += charlie_vel * (0.78f * dome_crown * (0.32f + 0.68f * fiber_tip));

    // Crisp tactile micro-fiber contrast (bright plush fiber tips vs shaded micro-bases)
    alb_moss *= lerp(0.70f, 1.30f, velvet_pile * 0.60f + meso_tuft * 0.40f);

    // Subtle decayed humus bits inside soil depressions
    float3 alb_litter = lerp(float3(0.088f, 0.056f, 0.028f), float3(0.185f, 0.122f, 0.060f), litter_tone)
                      * lerp(0.85f, 1.15f, humus_fine);

    float3 alb = lerp(lerp(alb_soil, alb_moss, moss_mask), alb_litter, litter_vis);
    // Soft non-black Root AO modulation + subtle forest dust in hollows
    alb *= lerp(1.0f, 0.42f, cavity_mask);
    alb  = lerp(alb, float3(0.072f, 0.064f, 0.048f), saturate(dust) * (1.0f - dome_crown) * 0.04f);
    alb  = clamp(alb, float3(0.010f, 0.010f, 0.008f), float3(0.292f, 0.288f, 0.115f));

    // -------------------------------------------------------------------------
    // 7. Strictly Matte Velvety Roughness [0.82, 0.96], metallic = 0.0
    // -------------------------------------------------------------------------
    float r_moss   = lerp(0.855f, 0.952f, saturate(0.36f + (1.0f - tip_w) * 0.34f + velvet_pile * 0.30f));
    float r_soil   = lerp(0.835f, 0.930f, saturate(0.58f - moist * 0.24f + humus_clod * 0.28f));
    float r_litter = lerp(0.825f, 0.890f, litter_tone);
    float r_total  = lerp(lerp(r_soil, r_moss, moss_mask), r_litter, litter_vis);
    r_total        = clamp(lerp(r_total, 0.956f, cavity_mask * 0.34f), 0.82f, 0.96f);

    MossCoreOut o;
    o.height_mm      = h_mm;
    o.albedo         = alb;
    o.roughness      = r_total;
    o.ao             = soft_ao;
    o.cavity         = cavity_mask;
    o.porosity       = lerp(0.82f, 0.68f, moss_mask);
    o.semantic_masks = float4(moss_mask, tip_w * moss_mask, litter_vis, cavity_mask);
    return o;
}

// -----------------------------------------------------------------------------
// F_v2 Express Factory Entry Point (`mat_bench.py --entry evalMoss`)
// -----------------------------------------------------------------------------
MaterialEvalOut evalMoss(float2 uv01, MaterialEcoTraits eco) {
    float cov   = (eco.moss_cover > 1e-4f) ? lerp(0.55f, 0.95f, saturate(eco.moss_cover)) : 0.85f;
    float moist = max(saturate(eco.wetness), 0.52f);
    MossCoreOut c = moss_eval_core(uv01, 0.0f, eco.seed, cov, moist, 0.44f, eco.wear, eco.dust);

    MaterialEvalOut m = mk_zero_eval_out();
    m.height_mm = c.height_mm;
    m.albedo    = c.albedo;
    m.roughness = c.roughness;
    m.metallic  = 0.0f;
    m.ao        = c.ao;
    m.cavity    = c.cavity;
    m.porosity  = c.porosity;
    if (eco.wetness > 1e-4f) {
        mk_apply_porosity(m, eco.wetness * 0.65f);
        m.roughness = clamp(m.roughness, 0.72f, 0.96f);
    }
    return mk_clamp_pbr(m);
}

// -----------------------------------------------------------------------------
// 3D Metric API (`test_moss_groundcover.py` & Biome/SurfaceField compatibility)
// -----------------------------------------------------------------------------
static MossCoreOut moss_eval_3d(float3 p_m, MossParams params) {
    float tile_m = max(params.cushion_scale_m * 9.1836735f, 0.25f);
    float2 uv01  = p_m.xy / tile_m;
    float  z_ph  = p_m.z / tile_m;
    return moss_eval_core(uv01, z_ph, params.seed, params.moss_coverage, params.moisture, params.tip_dryness, 0.25f, 0.12f);
}

public float evalMossHeight(float3 p_m, MossParams params) {
    return moss_eval_3d(p_m, params).height_mm * 0.001f;
}

public MossSample evalMoss(float3 p_m, MossParams params) {
    MossCoreOut center = moss_eval_3d(p_m, params);
    float eps     = max(params.grad_eps_m, 1e-5f);
    float inv2eps = 0.5f / eps;
    float3 grad   = float3(
        evalMossHeight(p_m + float3(eps, 0.0f, 0.0f), params) - evalMossHeight(p_m - float3(eps, 0.0f, 0.0f), params),
        evalMossHeight(p_m + float3(0.0f, eps, 0.0f), params) - evalMossHeight(p_m - float3(0.0f, eps, 0.0f), params),
        evalMossHeight(p_m + float3(0.0f, 0.0f, eps), params) - evalMossHeight(p_m - float3(0.0f, 0.0f, eps), params)
    ) * inv2eps;

    MossSample s;
    s.height_m         = center.height_mm * 0.001f;
    s.roughness        = center.roughness;
    s.metallic         = 0.0f;
    s._pad0            = 0.0f;
    s.gradient_xyz_mag = float4(grad, length(grad));
    s.albedo_linear    = float4(center.albedo, 1.0f);
    s.semantic_masks   = center.semantic_masks;
    return s;
}

#ifdef MOSS_STANDALONE_ENTRY
[shader("compute")]
[numthreads(1, 1, 1)]
public void evalMossBatch(
    uint3 tid : SV_DispatchThreadID,
    uniform MossParams params,
    StructuredBuffer<float4> inPositions,
    RWStructuredBuffer<MossSample> outSamples)
{
    uint idx = tid.x;
    outSamples[idx] = evalMoss(inPositions[idx].xyz, params);
}

[shader("compute")]
[numthreads(1, 1, 1)]
public void evalMossEcoTraits(RWStructuredBuffer<MossEcoTraits> outTraits) {
    outTraits[0] = defaultMossEcoTraits();
}

[shader("compute")]
[numthreads(1, 1, 1)]
public void evalMossSheenBatch(
    uint3 tid : SV_DispatchThreadID,
    StructuredBuffer<float4> inArgs,
    RWStructuredBuffer<float4> outSheen)
{
    uint idx = tid.x;
    float4 a = inArgs[idx]; // x=NdotV, y=roughness, z=tint_scale
    float3 tint = float3(0.20f, 0.24f, 0.05f) * a.z;
    outSheen[idx] = float4(moss_charlie_sheen_fuzz(a.x, a.y, tint), 1.0f);
}
#endif
