#pragma once
// =============================================================================
// Bob Procedural Material: Aged Cognac Bovine Leather Grain (F_v2 Express)
// License: MIT (100% clean-room implementation, zero external dependencies).
// Targets: Metal MSL/AIR (macOS), Vulkan SPIR-V, D3D12 HLSL SM 6.0 (Windows).
// =============================================================================

#include "../material_kit.slang"

MaterialEcoTraits defaultLeatherGrainEcoTraits(uint seed = 42u) {
    MaterialEcoTraits eco = mk_default_eco_traits(seed);
    eco.wetness    = 0.0f;
    eco.wear       = 0.40f;
    eco.moss_cover = 0.0f;
    eco.dust       = 0.06f;
    eco.scale_m    = 0.90f;
    return eco;
}

MaterialEvalOut evalLeatherGrain(float2 uv01, MaterialEcoTraits eco) {
    uint s = eco.seed;
    float wear = saturate(mk_finite_safe(eco.wear, 0.40f));
    float dust = saturate(mk_finite_safe(eco.dust, 0.06f));

    // 1. Multi-scale organic hide warp (supple fiber flow, zero lattice alignment)
    float2 uv_macro  = mk_domain_warp_tile(uv01, int2(3, 3), 0.062f, s + 11u);
    float2 uv_crease = mk_domain_warp_tile(uv01, int2(4, 4), 0.056f, s + 23u);
    float2 uv_peb    = mk_domain_warp_tile(uv01, int2(32, 32), 0.0040f, s + 41u);
    uv_peb           = mk_domain_warp_tile(uv_peb, int2(88, 88), 0.0017f, s + 59u);
    float2 uv_fine   = mk_domain_warp_tile(uv01, int2(60, 60), 0.0024f, s + 73u);

    // 2. Sculptural upholstery hide waves & smooth aniline patina
    float hide_broad = mk_fbm_tile(uv_macro, int2(2, 2), 3, 0.50f, s + 89u);
    float hide_mid   = mk_fbm_tile(uv_macro, int2(4, 4), 3, 0.48f, s + 107u);
    float fold_phase = (uv_crease.y * 2.0f + uv_crease.x * 1.0f) * MK_TAU + (hide_mid - 0.5f) * 2.2f;
    float fold_wave  = 0.5f + 0.5f * sin(fold_phase);
    float patina     = saturate(hide_broad * 0.56f + hide_mid * 0.22f + fold_wave * 0.22f);
    float wear_zone  = smoothstep(0.30f, 0.78f, patina);
    float macro_h    = (hide_broad - 0.5f) * 4.5f + (fold_wave - 0.5f) * 3.0f;

    // 3. Long, graceful fold & stretch creases (continuous wrinkles, zero choppy flecks)
    float cr_gate = smoothstep(0.25f, 0.78f, hide_broad);
    float cr_r1   = mk_ridged_tile(uv_crease, int2(2, 7), 3, 0.46f, s + 131u);
    float cr_r2   = mk_ridged_tile(uv_crease + float2(0.31f, 0.57f), int2(6, 2), 3, 0.45f, s + 157u);
    float cr_fine = mk_ridged_tile(uv_peb, int2(14, 28), 2, 0.48f, s + 179u);
    float crease_line = saturate(
        smoothstep(0.75f, 0.95f, cr_r1) * (0.45f + 0.55f * cr_gate) * 0.85f +
        smoothstep(0.79f, 0.96f, cr_r2) * (0.35f + 0.65f * (1.0f - cr_gate)) * 0.50f +
        smoothstep(0.81f, 0.97f, cr_fine) * 0.30f
    );
    float crease_lip = saturate(smoothstep(0.58f, 0.76f, cr_r1) * (1.0f - crease_line)) * cr_gate;

    // 4. Crisp organic rounded pebble grain (1.5-3mm skin pores, zero mud-crack polygons)
    MkVoronoiResult v_pri = mk_voronoi_tile(uv_peb,  int2(196, 196), 0.95f, s + 211u);
    MkVoronoiResult v_sec = mk_voronoi_tile(uv_fine, int2(320, 320), 0.96f, s + 241u);
    float cluster_soft    = mk_fbm_tile(uv_peb, int2(64, 64), 3, 0.52f, s + 269u);

    // Smooth rounded pillow domes with soft narrow organic furrows
    float dome_pri = pow(smoothstep(0.0f, 0.44f, v_pri.edge_dist), 0.54f) * (1.0f - 0.22f * saturate(v_pri.f1));
    float dome_sec = pow(smoothstep(0.0f, 0.48f, v_sec.edge_dist), 0.58f) * (1.0f - 0.18f * saturate(v_sec.f1));
    float cell_amp = lerp(0.84f, 1.16f, v_pri.cell_id.y);
    float pebble_h = saturate(dome_pri * 0.68f * cell_amp + dome_sec * 0.22f + cluster_soft * 0.14f);

    // Micro-dermis grain & hair-follicle pin-pores (prevents plastic/vinyl smoothness)
    float micro_grain = mk_fbm_tile(uv01, int2(256, 256), 3, 0.52f, s + 307u);
    float pore_noise  = mk_vnoise_tile(uv_fine, int2(400, 400), s + 337u);
    float pin_pore    = smoothstep(0.84f, 0.97f, pore_noise) * dome_pri;

    // Furrow, valley & burnished ridge masks
    float furrow = saturate((1.0f - smoothstep(0.01f, 0.26f, v_pri.edge_dist)) * 0.72f
                          + (1.0f - smoothstep(0.01f, 0.24f, v_sec.edge_dist)) * 0.28f);
    float valley = saturate(max(furrow * 0.85f, crease_line * 0.95f));
    float ridge  = smoothstep(0.42f, 0.84f, pebble_h) * (1.0f - crease_line * 0.76f);

    // 5. Metric height (mm): sculptural upholstery folds + crisp tactile pebble grain
    float h_mm = macro_h
               + (pebble_h - 0.5f) * 1.02f
               + crease_lip * 0.35f
               + (micro_grain - 0.5f) * 0.11f
               - pin_pore * 0.18f
               - crease_line * 1.55f;

    // 6. Aged cognac-brown linear albedo (rich chestnut depth + warm burnished ridges)
    float3 col_deep_furrow = float3(0.026f, 0.008f, 0.003f); // deep espresso-cognac pore groove
    float3 col_mid_cognac  = float3(0.130f, 0.038f, 0.011f); // rich aged cognac leather
    float3 col_warm_ridge  = float3(0.258f, 0.092f, 0.025f); // burnished lighter cognac crown
    float3 col_pullup      = float3(0.340f, 0.134f, 0.038f); // warm golden-cognac wear pull-up
    float3 col_dust        = float3(0.210f, 0.165f, 0.112f); // subtle dry settling dust

    float3 alb = lerp(col_deep_furrow, col_mid_cognac, smoothstep(0.05f, 0.62f, pebble_h));
    float ridge_sheen = ridge * (0.38f + 0.62f * wear_zone);
    alb = lerp(alb, col_warm_ridge, ridge_sheen * 0.72f);
    alb = lerp(alb, col_pullup, wear * ridge * wear_zone * 0.55f);

    // Per-pebble organic variation, broad patina modeling & subtle crease darkening
    alb *= lerp(0.91f, 1.09f, v_pri.cell_id.x);
    alb *= lerp(0.75f, 1.24f, patina);
    alb *= lerp(1.0f, 0.52f, crease_line);
    alb *= lerp(1.0f, 0.70f, pin_pore);
    alb  = lerp(alb, col_dust, dust * valley * 0.24f);

    // 7. Roughness: worn polished ridges [0.38, 0.52] vs dark matte furrows [0.68, 0.82]
    float ridge_rough  = lerp(0.50f, 0.38f, saturate(wear * 0.72f + wear_zone * 0.38f));
    ridge_rough       += (micro_grain - 0.5f) * 0.04f;
    float furrow_rough = lerp(0.69f, 0.82f, saturate(crease_line * 0.55f + (1.0f - patina) * 0.45f));
    float rough        = lerp(ridge_rough, furrow_rough, smoothstep(0.14f, 0.84f, valley));
    rough              = saturate(rough + pin_pore * 0.10f + dust * valley * 0.07f);

    MaterialEvalOut o = mk_zero_eval_out();
    o.height_mm = h_mm;
    o.albedo    = alb;
    o.roughness = clamp(rough, 0.38f, 0.82f);
    o.metallic  = 0.0f;
    o.ao        = saturate(1.0f - furrow * 0.32f - crease_line * 0.40f - pin_pore * 0.18f);
    o.cavity    = saturate(furrow * 0.74f + crease_line * 0.88f + pin_pore * 0.34f);
    o.porosity  = 0.55f;
    mk_apply_porosity(o, eco.wetness);
    return mk_clamp_pbr(o);
}
