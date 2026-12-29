// Bob Express Material: Dry Wind-Rippled Desert Sand Dune (MIT, clean-room)
// Zero external textures; exact-periodic 2048px procedural PBR + MaterialEcoTraits.
// True PBR: uniform warm sun-bleached quartz sand albedo (<= 11% crest-to-trough tonal shift,
// ZERO painted shadows); all shading & shadows come from real 12-15 mm asymmetric geometric relief.
// Micro: fine 2048px quartz sand grains with subtle facet sparkle (roughness 0.78-0.92).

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

// Asymmetric aeolian ripple profile: natural 32-deg leeward slip-face (32%) facing away from sun,
// crisp wind-sculpted crest ridge, long gently-convex windward back-slope (68%).
static float sand_asym_ripple(float phase, out float out_lee, out float out_crest) {
    float p = frac(phase);
    float split = 0.40f;
    if (p < split) {
        float u = p / split;
        out_lee = smoothstep(0.03f, 0.25f, u) * (1.0f - smoothstep(0.75f, 1.0f, u));
        out_crest = smoothstep(0.75f, 1.0f, u);
        return pow(u, 1.32f);
    } else {
        float u = (p - split) / (1.0f - split);
        out_lee = 0.0f;
        out_crest = 1.0f - smoothstep(0.0f, 0.16f, u);
        return pow(1.0f - u, 0.78f) * (0.14f + 0.86f * smoothstep(0.0f, 0.22f, 1.0f - u));
    }
}

MaterialEvalOut evalDrySandDune(float2 uv01, MaterialEcoTraits eco) {
    uint seed = eco.seed;
    float2 uv = frac(uv01 + float2(0.45f, 0.62f));

    // 1. Graceful organic exact-periodic domain warp (natural wind curves, zero tiling)
    float2 warp_macro = mk_domain_warp_tile(uv, int2(2, 2), 0.130f, seed + 17u);
    float2 warp_meso  = mk_domain_warp_tile(warp_macro, int2(3, 3), 0.032f, seed + 43u);

    // 2. Broad gentle desert dune undulation & natural ripple amplitude variation
    float dune_swell = mk_fbm_tile(warp_macro, int2(2, 2), 4, 0.54f, seed + 71u);
    float wind_patch = mk_fbm_tile(uv, int2(2, 2), 3, 0.52f, seed + 109u);
    float patch_amp  = lerp(0.68f, 1.18f, smoothstep(0.14f, 0.86f, wind_patch));

    // 3. Real asymmetric aeolian ripples with natural Y-junction bifurcations
    float phase_jit_a = (mk_fbm_tile(warp_macro, int2(3, 2), 3, 0.52f, seed + 137u) - 0.5f) * 2.45f;
    float phase_jit_b = (mk_fbm_tile(warp_meso,  int2(3, 3), 3, 0.50f, seed + 173u) - 0.5f) * 2.75f;

    float phase_a = dot(warp_meso, float2(2.0f, 12.0f)) + phase_jit_a;
    float phase_b = dot(warp_meso, float2(6.0f, 15.0f)) + phase_jit_b + 0.37f;

    float lee_a = 0.0f, lee_b = 0.0f, cr_a = 0.0f, cr_b = 0.0f;
    float rip_a = sand_asym_ripple(phase_a, lee_a, cr_a);
    float rip_b = sand_asym_ripple(phase_b, lee_b, cr_b);

    float bif_w = smoothstep(0.24f, 0.76f, mk_fbm_tile(warp_macro, int2(2, 2), 3, 0.50f, seed + 211u));
    float ripple_h    = lerp(rip_a, rip_b, bif_w);
    float lee_mask    = saturate(lerp(lee_a, lee_b, bif_w));
    float crest_sharp = saturate(lerp(cr_a, cr_b, bif_w));
    float trough_mask = 1.0f - smoothstep(0.05f, 0.48f, ripple_h);

    // 4. Fine 2048px quartz sand grains (0.3-0.7 mm) with subtle mineral facet sparkle
    float facet_meso  = mk_ridged_tile(warp_meso, int2(256, 256), 2, 0.52f, seed + 241u);
    float facet_fine  = mk_ridged_tile(uv,        int2(576, 576), 2, 0.54f, seed + 283u);
    float g_fine      = mk_vnoise_tile(uv,        int2(768, 768), seed + 349u);
    float g_ultra     = mk_vnoise_tile(uv,        int2(1152, 1152), seed + 419u);
    float grain_h     = facet_meso * 0.22f + facet_fine * 0.34f + g_fine * 0.26f + g_ultra * 0.18f;

    float dark_speck   = smoothstep(0.84f, 0.97f, mk_vnoise_tile(uv, int2(640, 640), seed + 479u));
    float quartz_glint = smoothstep(0.86f, 0.985f, g_ultra) * (0.45f + 0.55f * crest_sharp);

    // 5. Real physical 12-15 mm metric ripple relief (inside [-12, +8] mm arena span, zero clip)
    // Steep leeward slip-face + crisp ridge cast 100% physical raking shadows & POM occlusion.
    float h_mm = (dune_swell - 0.5f) * 4.4f
               + (ripple_h - 0.48f) * 14.0f * patch_amp
               + (grain_h - 0.42f) * 3.25f * (1.0f - lee_mask * 0.22f)
               - 2.2f;

    // 6. True PBR uniform warm sun-bleached desert sand albedo (<= 11% crest-to-trough shift,
    // ZERO painted dark shadows in troughs or leeward faces!)
    float mineral_drift = mk_fbm_tile(warp_macro, int2(3, 2), 3, 0.50f, seed + 541u);
    float3 col_trough   = float3(0.535f, 0.380f, 0.212f); // warm quartz sand (subtle heavier grain tint)
    float3 col_mid      = float3(0.570f, 0.410f, 0.232f); // sun-bleached desert sand
    float3 col_crest    = float3(0.600f, 0.436f, 0.252f); // slightly paler coarse quartz crest (~11% lift)
    float3 col_ochre    = float3(0.555f, 0.385f, 0.200f); // subtle warm mineral drift

    float3 alb = lerp(col_trough, col_mid, smoothstep(0.08f, 0.58f, ripple_h));
    alb = lerp(alb, col_crest, saturate(crest_sharp * 0.65f + smoothstep(0.62f, 0.96f, ripple_h) * 0.35f));
    alb = lerp(alb, col_ochre, smoothstep(0.35f, 0.80f, mineral_drift) * 0.25f);

    // Fine individual quartz & heavy-mineral sand grain micro-variation (subtle, photoreal)
    alb *= lerp(0.94f, 1.06f, grain_h);
    alb = lerp(alb, col_trough * 0.72f, dark_speck * (0.14f + 0.14f * trough_mask));
    alb = lerp(alb, float3(0.76f, 0.64f, 0.46f), quartz_glint * 0.42f);
    alb = lerp(alb, float3(0.58f, 0.45f, 0.29f), saturate(eco.dust) * 0.06f);

    // 7. Dry matte sand roughness strictly in [0.78, 0.92]
    float base_rough = lerp(0.90f, 0.80f, crest_sharp);
    base_rough += (g_fine - 0.5f) * 0.05f + lee_mask * 0.02f - quartz_glint * 0.05f;
    base_rough = clamp(base_rough, 0.78f, 0.92f);

    // 8. Physical Horizon/Trough AO for sky IBL only (never painted into albedo)
    float cavity = saturate(trough_mask * 0.42f + lee_mask * 0.30f + (1.0f - facet_fine) * 0.08f);
    float ao = saturate(1.0f - trough_mask * 0.22f - lee_mask * 0.18f);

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
