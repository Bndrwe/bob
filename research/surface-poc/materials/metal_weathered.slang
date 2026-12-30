// =============================================================================
// Bob Express Material Factory (F_v2): Real Brushed Forged Steel & Weathered Iron
// License: MIT (100% clean-room procedural, zero external textures).
// Use cases: interiors, door handles, luminaires, armor, wrought iron plates.
//
// Physical PBR Contract:
//   - Clean brushed/forged steel: metallic in [0.92, 1.00], roughness in [0.22, 0.42]
//     with neutral-warm forged steel linear F0 reflectance [0.20..0.84].
//   - Subtle crevice iron-oxide patina: metallic == 0.00, roughness in [0.80, 0.92]
//     (dark charcoal-scale patina strictly inside micro-crevices; ZERO orange blobs).
//   - 2048px fine directional anisotropic brush scratches & forged hammer micro-facets.
// =============================================================================

#include "../material_kit.slang"

MaterialEcoTraits defaultMetalWeatheredEcoTraits(uint seed = 42u) {
    MaterialEcoTraits eco = mk_default_eco_traits(seed);
    eco.wetness    = 0.0f;
    eco.wear       = 0.46f;
    eco.moss_cover = 0.0f;
    eco.dust       = 0.18f;
    eco.scale_m    = 0.60f;
    return eco;
}

MaterialEvalOut evalMetalWeathered(float2 uv01, MaterialEcoTraits eco) {
    uint s = eco.seed;
    float wear = saturate(mk_finite_safe(eco.wear, 0.46f));
    float dust = saturate(mk_finite_safe(eco.dust, 0.18f));

    // 1. Tactile forged hammer-peen facets & rolled steel undulation (ZERO Voronoi web)
    float2 uv_w1 = mk_domain_warp_tile(uv01, int2(4, 4), 0.042f, s + 11u);
    float2 uv_w2 = mk_domain_warp_tile(uv01, int2(11, 11), 0.020f, s + 29u);
    MkCushionResult dent_l = mk_cushion_mounds_tile(uv_w1, int2(8, 8), s + 43u);
    MkCushionResult dent_s = mk_cushion_mounds_tile(uv_w2, int2(18, 18), s + 61u);
    float plate_roll = mk_fbm_tile(uv_w1, int2(4, 4), 4, 0.54f, s + 79u) - 0.5f;

    float dent_hollow = saturate((1.0f - dent_l.height) * 0.56f + (1.0f - dent_s.height) * 0.44f);
    float dent_crown  = smoothstep(0.40f, 0.88f, dent_l.height * 0.56f + dent_s.height * 0.44f);
    float forge_h     = (0.48f - dent_hollow) * 3.60f + dent_crown * 1.30f + plate_roll * 1.85f;

    // 2. Forged steel scale mottling & fine 2D crystalline forged relief (broadens 2D FFT)
    float temper_var = mk_fbm_tile(uv_w1, int2(7, 7), 4, 0.56f, s + 103u);
    float scale_mid  = mk_fbm_tile(uv_w2, int2(24, 24), 4, 0.58f, s + 131u);
    float forge_pore = mk_ridged_tile(uv_w2, int2(48, 48), 3, 0.58f, s + 157u);
    float micro_pit  = smoothstep(0.54f, 0.86f, 1.0f - (scale_mid * 0.62f + (1.0f - forge_pore) * 0.38f));

    // 3. 2048px fine directional brushed steel grain (multi-pass organic warp -> zero FFT spike)
    float2 uv_b  = mk_domain_warp_tile(uv01, int2(8, 8), 0.024f, s + 191u);
    float b_fine = mk_fbm_tile(uv_b, int2(52, 300), 3, 0.55f, s + 211u);
    float b_med  = mk_fbm_tile(uv_b, int2(26, 130), 2, 0.52f, s + 239u);
    float b_hair = mk_ridged_tile(uv_b, int2(38, 220), 2, 0.50f, s + 263u);
    float b_env  = smoothstep(0.14f, 0.86f, mk_fbm_tile(uv_w1, int2(6, 6), 3, 0.52f, s + 281u));
    float brush_sig = ((b_fine - 0.5f) * 0.50f + (b_med - 0.5f) * 0.28f + (b_hair - 0.45f) * 0.36f)
                    * (0.50f + 0.50f * b_env);

    // Crisp multi-angle metallic wear scratches (diagonal shears, exact integer tileability)
    float2 uv_s1 = frac(float2(uv_b.x, uv_b.y + uv_b.x * 1.0f));
    float2 uv_s2 = frac(float2(uv_b.x + uv_b.y * 1.0f, uv_b.y));
    float sc1 = smoothstep(0.83f, 0.970f, mk_ridged_tile(uv_s1, int2(24, 135), 2, 0.48f, s + 311u));
    float sc2 = smoothstep(0.85f, 0.975f, mk_ridged_tile(uv_s2, int2(125, 22), 2, 0.48f, s + 347u));
    float wear_scratch = saturate((sc1 * 0.85f + sc2 * 0.65f) * (0.50f + 0.50f * wear));

    // 4. Very subtle dark charcoal-iron-oxide patina strictly in deepest forged micro-crevices
    float ox_macro = mk_fbm_tile(uv_w1, int2(9, 9), 4, 0.58f, s + 383u);
    float ox_grain = mk_fbm_tile(uv_w2, int2(64, 64), 4, 0.64f, s + 419u);
    float ox_micro = mk_ridged_tile(uv01, int2(128, 128), 3, 0.58f, s + 449u);

    float cavity_raw = saturate(dent_hollow * 0.58f + micro_pit * 0.50f + (1.0f - temper_var) * 0.18f);
    float ox_drive   = dent_hollow * 0.42f + micro_pit * 0.34f + ox_macro * 0.18f
                     + ox_grain * 0.22f + ox_micro * 0.10f + dust * 0.08f - 0.21f;

    // Tight PBR transition [0.436, 0.450] keeps clean metal vs matte crevice oxide crisp
    float oxide_mask  = smoothstep(0.436f, 0.450f, ox_drive);
    float oxide_core  = smoothstep(0.450f, 0.660f, ox_drive);
    float tarnish_rim = smoothstep(0.250f, 0.438f, ox_drive) * (1.0f - oxide_mask);

    // 5. Metric height (mm): crisp tactile brushed & forged steel relief + granular micro-pits
    float h_steel = forge_h + brush_sig * 1.15f + (forge_pore - 0.45f) * 0.62f
                  - micro_pit * 1.25f - wear_scratch * 0.82f;
    float h_oxide = (ox_grain - 0.5f) * 0.72f + (ox_micro - 0.45f) * 0.48f;
    float height_mm = h_steel - smoothstep(0.32f, 0.56f, ox_drive) * 0.55f + oxide_mask * h_oxide;

    // 6. Physically-calibrated neutral-warm forged steel conductor F0 albedo
    float3 dark_forged  = float3(0.20f, 0.196f, 0.192f);
    float3 brushed_iron = float3(0.54f, 0.532f, 0.518f);
    float3 bright_steel = float3(0.84f, 0.832f, 0.816f);

    float steel_tone = saturate(0.34f + dent_crown * 0.38f + (temper_var - 0.48f) * 0.48f
                              + brush_sig * 0.68f - dent_hollow * 0.34f - micro_pit * 0.32f + wear * 0.16f);
    float3 metal_alb = lerp(dark_forged, brushed_iron, smoothstep(0.05f, 0.46f, steel_tone));
    metal_alb = lerp(metal_alb, bright_steel, smoothstep(0.46f, 0.92f, steel_tone + wear_scratch * 0.62f));
    // Broad organic dark oil-quenched / heat-scale tarnish surrounding forged hollows (still 100% metal)
    metal_alb = lerp(metal_alb, metal_alb * float3(0.46f, 0.44f, 0.42f), tarnish_rim * 0.85f);

    // Subtle dark charcoal-iron-oxide crevice patina (dark mill-scale & subtle warm umber, ZERO orange!)
    float3 ox_charcoal = float3(0.022f, 0.019f, 0.017f);
    float3 ox_umber    = float3(0.044f, 0.032f, 0.024f);
    float3 ox_patina   = float3(0.068f, 0.046f, 0.030f);
    float ox_var       = saturate(ox_grain * 0.56f + ox_micro * 0.44f);
    float3 oxide_alb   = lerp(ox_charcoal, ox_umber, smoothstep(0.15f, 0.66f, ox_var));
    oxide_alb = lerp(oxide_alb, ox_patina, smoothstep(0.68f, 0.95f, ox_var) * (1.0f - oxide_core * 0.40f));

    float3 albedo = lerp(metal_alb, oxide_alb, oxide_mask);

    // 7. Strict PBR metallic & roughness contract
    // Clean metal: metallic in [0.92, 1.00], roughness in [0.22, 0.42]
    // Crevice oxide: metallic == 0.00,       roughness in [0.80, 0.92]
    float metal_r = lerp(0.392f, 0.222f, saturate(steel_tone * 0.82f + wear_scratch * 0.42f));
    metal_r       = clamp(metal_r + (0.5f - b_fine) * 0.035f + tarnish_rim * 0.03f, 0.22f, 0.398f);
    float metal_m = clamp(lerp(0.93f, 1.00f, saturate(steel_tone * 0.85f + wear_scratch * 0.30f)), 0.92f, 1.00f);

    float oxide_r = clamp(lerp(0.81f, 0.92f, ox_var * 0.60f + oxide_core * 0.40f), 0.80f, 0.92f);

    float roughness = lerp(metal_r, oxide_r, oxide_mask);
    float metallic  = lerp(metal_m, 0.0f, oxide_mask);

    // 8. Micro AO, cavity & porosity
    float cavity = saturate(cavity_raw * 0.65f + oxide_mask * 0.35f + wear_scratch * 0.18f);
    float ao     = saturate(1.0f - dent_hollow * 0.34f - micro_pit * 0.30f - oxide_core * 0.44f - wear_scratch * 0.14f);

    MaterialEvalOut o = mk_zero_eval_out();
    o.height_mm = height_mm;
    o.albedo    = albedo;
    o.roughness = roughness;
    o.metallic  = metallic;
    o.ao        = ao;
    o.cavity    = cavity;
    o.porosity  = lerp(0.05f, 0.72f, oxide_mask);
    mk_apply_porosity(o, eco.wetness);
    return mk_clamp_pbr(o);
}
