// Bob Express Material: Dry Wind-Rippled Desert Sand Dune (MIT, clean-room)
// Zero external textures; exact-periodic 2048px procedural PBR + MaterialEcoTraits.
// Macro: sweeping desert dune slope + graceful asymmetric aeolian ripples with natural Y-bifurcations.
// Meso: golden-hour Namib/Sahara mineral sorting (luminous honey-quartz crests vs burnt-cinnamon troughs).
// Micro: tack-sharp 2048px faceted quartz & heavy-mineral sand grains with sparkle (roughness 0.78-0.92).

#include "../material_kit.slang"

struct DrySandEcoTraits {
    float soil_fertility;
    float crevice_growth;
    float root_tint_weight;
    float moisture_bias;
};

DrySandEcoTraits defaultDrySandEcoTraits() {
    DrySandEcoTraits t;
    t.soil_fertility   = 0.08f;
    t.crevice_growth   = 0.05f;
    t.root_tint_weight = 0.20f;
    t.moisture_bias    = 0.10f;
    return t;
}

// Asymmetric aeolian ripple profile: crisp leeward slip-face (25%) facing away from sun,
// sculpted wind crest, long gently-convex windward back-slope (75%).
static float sand_asym_ripple(float phase, out float out_lee, out float out_crest) {
    float p = frac(phase);
    float split = 0.25f;
    if (p < split) {
        float u = p / split;
        out_lee = smoothstep(0.02f, 0.22f, u) * (1.0f - smoothstep(0.76f, 1.0f, u));
        out_crest = smoothstep(0.76f, 1.0f, u);
        return pow(u, 1.44f);
    } else {
        float u = (p - split) / (1.0f - split);
        out_lee = 0.0f;
        out_crest = 1.0f - smoothstep(0.0f, 0.16f, u);
        return pow(1.0f - u, 0.78f) * (0.14f + 0.86f * smoothstep(0.0f, 0.24f, 1.0f - u));
    }
}

MaterialEvalOut evalDrySandDune(float2 uv01, MaterialEcoTraits eco) {
    uint seed = eco.seed;
    float2 uv = frac(uv01 + float2(0.45f, 0.62f));

    // 1. Graceful organic exact-periodic domain warp (natural wind curves, zero tiling)
    float2 warp_macro = mk_domain_warp_tile(uv, int2(2, 2), 0.145f, seed + 17u);
    float2 warp_meso  = mk_domain_warp_tile(warp_macro, int2(3, 3), 0.032f, seed + 43u);

    // 2. Broad sculptural desert dune swell (dramatic golden-hour macro light-and-shadow)
    float dune_lee = 0.0f, dune_cr = 0.0f;
    float dune_phase = dot(warp_macro, float2(1.0f, 2.0f)) - 0.24f + (mk_fbm_tile(uv, int2(2, 2), 3, 0.5f, seed + 61u) - 0.5f) * 0.9f;
    float dune_form  = sand_asym_ripple(dune_phase, dune_lee, dune_cr);
    float dune_swell = mk_fbm_tile(warp_macro, int2(2, 2), 4, 0.55f, seed + 71u);
    float wind_patch = mk_fbm_tile(uv, int2(2, 2), 3, 0.52f, seed + 109u);
    float patch_amp  = lerp(0.18f, 1.44f, smoothstep(0.14f, 0.86f, wind_patch));

    // 3. Graceful asymmetric aeolian ripples with natural Y-junction bifurcations (zero FFT peak)
    float phase_jit_a = (mk_fbm_tile(warp_macro, int2(3, 2), 3, 0.52f, seed + 137u) - 0.5f) * 2.55f;
    float phase_jit_b = (mk_fbm_tile(warp_meso,  int2(3, 3), 3, 0.50f, seed + 173u) - 0.5f) * 2.85f;

    float phase_a = dot(warp_meso, float2(2.0f, 13.0f)) + phase_jit_a;
    float phase_b = dot(warp_meso, float2(6.0f, 16.0f)) + phase_jit_b + 0.37f;

    float lee_a = 0.0f, lee_b = 0.0f, cr_a = 0.0f, cr_b = 0.0f;
    float rip_a = sand_asym_ripple(phase_a, lee_a, cr_a);
    float rip_b = sand_asym_ripple(phase_b, lee_b, cr_b);

    float bif_w = smoothstep(0.24f, 0.76f, mk_fbm_tile(warp_macro, int2(2, 2), 3, 0.50f, seed + 211u));
    float ripple_h    = lerp(rip_a, rip_b, bif_w);
    float lee_mask    = saturate(lerp(lee_a, lee_b, bif_w));
    float crest_sharp = saturate(lerp(cr_a, cr_b, bif_w));
    float trough_mask = 1.0f - smoothstep(0.05f, 0.50f, ripple_h);

    // 4. Physical 0.3-0.6 mm ultra-fine faceted quartz & heavy-mineral sand grains at 2048px
    float facet_meso  = mk_ridged_tile(warp_meso, int2(256, 256), 2, 0.54f, seed + 241u);
    float facet_fine  = mk_ridged_tile(uv,        int2(576, 576), 2, 0.56f, seed + 283u);
    float facet_ultra = mk_ridged_tile(uv,        int2(960, 960), 1, 0.55f, seed + 317u);
    float g_fine      = mk_vnoise_tile(uv,        int2(768, 768), seed + 349u);
    float g_ultra     = mk_vnoise_tile(uv,        int2(1152, 1152), seed + 419u);

    float q_peak_a = pow(mk_vnoise_tile(uv, int2(288, 288), seed + 443u), 2.8f);
    float q_peak_b = pow(mk_vnoise_tile(uv, int2(576, 576), seed + 461u), 2.6f);
    float grain_h  = facet_meso * 0.22f + facet_fine * 0.36f + facet_ultra * 0.24f + g_ultra * 0.18f;

    float dark_grain   = smoothstep(0.71f, 0.91f, mk_vnoise_tile(uv, int2(640, 640), seed + 479u));
    float pale_grain   = smoothstep(0.65f, 0.89f, mk_vnoise_tile(uv, int2(896, 896), seed + 503u));
    float quartz_glint = smoothstep(0.84f, 0.985f, g_ultra) * (0.45f + 0.55f * crest_sharp);

    // 5. Metric height centered at -2.2 mm (strictly inside [-12, +8] mm arena span, zero clip)
    float h_mm = (dune_form - 0.5f) * 6.8f
               + (dune_swell - 0.5f) * 2.2f
               + (ripple_h - 0.46f) * 8.0f * patch_amp
               + (grain_h - 0.38f) * 4.75f * (1.0f - lee_mask * 0.25f)
               + (q_peak_a * 1.50f + q_peak_b * 1.15f) * (0.30f + 0.70f * trough_mask)
               - 2.2f;

    // 6. Vibrant golden-hour Namib/Sahara desert sand palette (linear RGB, AgX-calibrated)
    float mineral_drift = mk_fbm_tile(warp_macro, int2(3, 2), 3, 0.52f, seed + 541u);
    float3 col_trough   = float3(0.085f, 0.030f, 0.008f); // deep burnt-cinnamon trough
    float3 col_mid      = float3(0.805f, 0.435f, 0.132f); // vibrant golden-apricot Sahara sand
    float3 col_crest    = float3(0.950f, 0.825f, 0.450f); // luminous sunlit honey-quartz crest
    float3 col_ochre    = float3(0.600f, 0.230f, 0.055f); // rich iron-oxide terracotta drift

    float3 alb = lerp(col_trough, col_mid, smoothstep(0.05f, 0.56f, ripple_h));
    alb = lerp(alb, col_crest, saturate(crest_sharp * 0.86f + smoothstep(0.58f, 0.95f, ripple_h) * 0.44f));
    alb = lerp(alb, col_ochre, smoothstep(0.32f, 0.82f, mineral_drift) * 0.28f);
    alb *= lerp(0.55f, 1.18f, dune_form);
    alb *= lerp(1.0f, 0.62f, lee_mask * 0.82f);

    // Crisp crystalline mineral grain breakup & sunlit quartz sparkle
    alb *= lerp(0.75f, 1.27f, grain_h);
    alb = lerp(alb, col_trough * 0.36f, dark_grain * (0.40f + 0.34f * trough_mask));
    alb = lerp(alb, col_crest * 1.12f, pale_grain * (0.30f + 0.30f * crest_sharp));
    alb = lerp(alb, float3(0.95f, 0.88f, 0.60f), quartz_glint * 0.72f);
    alb = lerp(alb, float3(0.56f, 0.40f, 0.20f), saturate(eco.dust) * 0.08f);

    // 7. Dry matte sand roughness strictly in [0.78, 0.92]
    float base_rough = lerp(0.91f, 0.79f, crest_sharp);
    base_rough += (g_fine - 0.5f) * 0.05f + lee_mask * 0.025f - quartz_glint * 0.05f;
    base_rough = clamp(base_rough, 0.78f, 0.92f);

    // 8. Soft trough AO & leeward raking shadow depth (zero Voronoi cracks)
    float cavity = saturate(trough_mask * 0.50f + lee_mask * 0.40f + (1.0f - facet_fine) * 0.14f);
    float ao = saturate(1.0f - trough_mask * 0.30f - lee_mask * 0.30f - dune_lee * 0.28f);

    MaterialEvalOut o = mk_zero_eval_out();
    o.height_mm = h_mm;
    o.albedo    = alb;
    o.roughness = base_rough;
    o.metallic  = 0.0f;
    o.ao        = ao;
    o.cavity    = cavity;
    o.porosity  = 0.86f;

    if (eco.wetness > 1e-4f) {
        mk_apply_porosity(o, eco.wetness);
    }
    return mk_clamp_pbr(o);
}
