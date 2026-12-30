// Bob Express Material: Dry Wind-Rippled Desert Sand Dune (MIT, clean-room)
// AAA Standard (Journey GDC / AC Origins):
//   - Gentle 1:18 silky asymmetric aeolian ripples (2.5-5.5 mm relief, smooth wind-pinched crest)
//   - Slope-aware & wind-exposure responsive: evalDrySandDuneEnv(uv, eco/seed, wind, slope)
//     * High wind + low slope: long sweeping bifurcated aeolian ripples
//     * Steep slip-face (slope > 0.35): ripples dissolve into ultra-smooth gravity striations
//     * Sheltered (wind == 0.0): zero ripples, soft macro undulation + fine quartz grain
//   - Ultra-fine Gaussian quartz micro-grains (0.12-0.28 mm effective micro-relief at 2048px)
//   - Sparse microfacet quartz sparkle (<1.5% micro-pixels dropping roughness to 0.14-0.22;
//     dry matte sand base strictly 0.85-0.94, metallic = 0.0)
//   - Ultra-clean warm quartz albedo (<= 6% crest-to-trough tonal shift, zero painted stripes)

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

// Smooth C-infinity asymmetric aeolian ripple profile (1:18 silky wave, zero sandstone stair kink).
// Long gently convex windward slope (~68%) rising to a delicate, wind-pinched silky crest,
// descending smoothly down a ~26-deg leeward slip-face into a soft concave trough.
static float sand_silky_ripple(float phase, out float out_lee, out float out_crest) {
    float theta = frac(phase) * MK_TAU;
    // Skewed phase: natural aeolian asymmetry with smooth windward convex rise & silky lee slope
    float skew = theta + 0.80f * sin(theta) + 0.24f * sin(2.0f * theta);
    float wave = 0.5f - 0.5f * cos(skew);

    // Subtle delicate crest pinch (silky wind-formed ridge, never a hard 45-deg cliff)
    float h = saturate(pow(wave, 1.32f) * 0.90f + wave * 0.10f);

    // Analytic leeward & crest masks for subtle sky IBL AO and saltation grain sorting
    float slope_est = sin(skew);
    out_lee   = smoothstep(0.02f, 0.72f, -slope_est) * smoothstep(0.03f, 0.62f, 1.0f - h);
    out_crest = smoothstep(0.74f, 0.99f, h);
    return h;
}

MaterialEvalOut evalDrySandDuneEnv(
    float2 uv01,
    MaterialEcoTraits eco,
    float wind_exposure,
    float slope_steepness
) {
    uint seed = eco.seed;
    float2 uv = frac(uv01 + float2(0.37f, 0.58f));

    float wind_w   = saturate(wind_exposure);
    // Above slope ~0.35 (angle of repose / dune slip-face), ripples fade into gravity striations
    float slip_w   = smoothstep(0.32f, 0.56f, slope_steepness);
    float ripple_w = wind_w * (1.0f - slip_w);

    // 1. Graceful sweeping organic wind-flow warp (natural dune curves, breaks FFT periodicity)
    float2 warp_macro = mk_domain_warp_tile(uv, int2(2, 2), 0.115f, seed + 17u);
    float2 warp_meso  = mk_domain_warp_tile(warp_macro, int2(3, 3), 0.032f, seed + 43u);

    // 2. Broad silky macro dune undulation & natural wind-gust ripple amplitude variation
    float dune_swell = mk_fbm_tile(warp_macro, int2(2, 2), 4, 0.54f, seed + 71u);
    float wind_patch = mk_fbm_tile(warp_macro, int2(3, 2), 3, 0.54f, seed + 109u);
    float patch_amp  = lerp(0.54f, 1.14f, smoothstep(0.08f, 0.88f, wind_patch));

    // 3. Long, silky 1:18 aeolian ripples with organic Y-junction bifurcations & natural spacing drift
    float phase_jit_a = (mk_fbm_tile(warp_macro, int2(3, 2), 3, 0.52f, seed + 137u) - 0.5f) * 2.25f;
    float phase_jit_b = (mk_fbm_tile(warp_meso,  int2(3, 3), 3, 0.52f, seed + 173u) - 0.5f) * 2.45f;

    float phase_a = dot(warp_meso, float2(3.0f, 10.0f)) + phase_jit_a;
    float phase_b = dot(warp_meso, float2(6.0f, 15.0f)) + phase_jit_b + 0.41f;

    float lee_a = 0.0f, lee_b = 0.0f, cr_a = 0.0f, cr_b = 0.0f;
    float rip_a = sand_silky_ripple(phase_a, lee_a, cr_a);
    float rip_b = sand_silky_ripple(phase_b, lee_b, cr_b);

    float bif_field = mk_fbm_tile(warp_macro, int2(2, 2), 3, 0.54f, seed + 211u);
    float bif_w     = smoothstep(0.20f, 0.80f, bif_field);

    float ripple_h    = lerp(rip_a, rip_b, bif_w);
    float lee_mask    = saturate(lerp(lee_a, lee_b, bif_w)) * ripple_w;
    float crest_mask  = saturate(lerp(cr_a, cr_b, bif_w)) * ripple_w;
    float trough_mask = (1.0f - smoothstep(0.06f, 0.48f, ripple_h)) * ripple_w;

    // Subtle wind-scoured saltation micro-undulation (breaks artificial 1D regularity)
    float wind_scour  = (mk_fbm_tile(warp_meso, int2(5, 16), 3, 0.52f, seed + 233u) - 0.5f) * 1.15f * ripple_w;

    // 4. Gravity slip-face striations (active when slope_steepness > 0.35)
    // Ultra-smooth vertical flow streaks where loose sand glides down the dune face
    float slip_flow = mk_fbm_tile(float2(warp_macro.x, uv.y), int2(22, 2), 3, 0.46f, seed + 257u);
    float slip_fine = mk_vnoise_tile(uv, int2(56, 4), seed + 293u);
    float slip_h    = ((slip_flow - 0.5f) * 0.90f + (slip_fine - 0.5f) * 0.25f) * slip_w;

    // 5. Ultra-fine Gaussian quartz micro-grains (Journey GDC: 0.12-0.28 mm effective micro-relief)
    // Central-limit sum of 4 high-frequency layers normalized to real ~0.24 mm grain height
    float g0 = mk_vnoise_tile(uv, int2(512,  512),  seed + 349u);
    float g1 = mk_vnoise_tile(uv, int2(768,  768),  seed + 419u);
    float g2 = mk_vnoise_tile(uv, int2(1024, 1024), seed + 479u);
    float g3 = mk_vnoise_tile(uv, int2(1536, 1536), seed + 541u);
    float grain_gauss = (g0 + g1 + g2 + g3) * 0.25f;

    // Crisp individual sub-mm sand grain micro-facets at 1536 resolution
    int2 g_cell    = int2(floor(uv * 1536.0f));
    int2 g_wrap    = mk_wrap_i2(g_cell, int2(1536, 1536));
    float g_cell_h = mk_hash21(g_wrap, seed + 587u);

    // 6. Sparse microfacet quartz crystal sparkle (< 1.5% of micro-pixels at 2048px)
    float sp_hash  = mk_hash21(g_wrap, seed + 613u);
    float sp_val   = mk_hash21(g_wrap, seed + 647u);
    float sparkle  = (sp_hash > 0.987f) ? 1.0f : 0.0f; // exact ~1.3% of micro-pixels

    // 7. Physical metric height (mm):
    //    - Ripples: ~3.4-5.5 mm via patch_amp -> true 1:18 silky aeolian wave
    //    - Micro-grain: effective ~0.16-0.28 mm (crisp fine quartz grains, slightly smoother on lee face)
    float h_macro     = (dune_swell - 0.5f) * 4.6f;
    float h_ripple    = (ripple_h - 0.5f) * 5.5f * patch_amp * ripple_w;
    float grain_scale = lerp(1.0f, 0.72f, lee_mask) * (1.0f + 0.15f * crest_mask);
    float h_grain     = ((grain_gauss - 0.5f) * 0.96f + (g_cell_h - 0.5f) * 0.30f) * grain_scale;
    float h_mm        = h_macro + h_ripple + wind_scour + slip_h + h_grain;

    // 8. Ultra-clean warm natural desert quartz sand albedo (<= 6% crest-to-trough shift)
    float mineral_drift = mk_fbm_tile(warp_macro, int2(2, 2), 3, 0.48f, seed + 701u);
    float3 col_trough   = float3(0.562f, 0.386f, 0.202f); // warm sun-lit desert quartz
    float3 col_crest    = float3(0.594f, 0.409f, 0.214f); // ~5.7% gentle crest lift (<= 6%)
    float3 col_warm     = float3(0.580f, 0.392f, 0.196f); // subtle golden ochre warmth

    float crest_blend = saturate(lerp(0.5f, ripple_h, ripple_w) * 0.65f + crest_mask * 0.35f);
    float3 alb = lerp(col_trough, col_crest, smoothstep(0.10f, 0.90f, crest_blend));
    alb = lerp(alb, col_warm, smoothstep(0.30f, 0.78f, mineral_drift) * 0.22f);

    // Fine individual quartz & trace mineral sand grain micro-tonality (subtle, photographic)
    alb *= lerp(0.95f, 1.05f, grain_gauss);
    alb *= lerp(0.97f, 1.03f, g_cell_h);
    float trace_mineral = (mk_hash21(g_wrap, seed + 769u) > 0.960f) ? 1.0f : 0.0f;
    alb = lerp(alb, col_trough * 0.74f, trace_mineral * 0.28f);
    alb = lerp(alb, float3(0.78f, 0.65f, 0.46f), sparkle * 0.35f);
    alb = lerp(alb, float3(0.60f, 0.46f, 0.28f), saturate(eco.dust) * 0.05f);

    // 9. Dry matte sand base roughness strictly in [0.85, 0.94]; sparkle crystals drop to [0.14, 0.22]
    float base_rough = lerp(0.92f, 0.87f, crest_mask);
    base_rough += (grain_gauss - 0.5f) * 0.05f + lee_mask * 0.015f;
    base_rough = clamp(base_rough, 0.85f, 0.94f);
    float sparkle_rough = lerp(0.14f, 0.22f, sp_val);
    float final_rough = lerp(base_rough, sparkle_rough, sparkle);

    // 10. Subtle physical AO/cavity for sky IBL (never heavy carved crevices)
    float cavity = saturate(trough_mask * 0.28f + lee_mask * 0.22f);
    float ao     = saturate(1.0f - trough_mask * 0.16f - lee_mask * 0.14f);

    MaterialEvalOut o = mk_zero_eval_out();
    o.height_mm = h_mm;
    o.albedo    = alb;
    o.roughness = final_rough;
    o.metallic  = 0.0f;
    o.ao        = ao;
    o.cavity    = cavity;
    o.porosity  = 0.86f;

    if (eco.wetness > 1e-4f) {
        mk_apply_porosity(o, eco.wetness);
    }
    return mk_clamp_pbr(o);
}

// Convenience overload matching evalDrySandDuneEnv(uv, seed, wind_exposure, slope_steepness)
MaterialEvalOut evalDrySandDuneEnv(
    float2 uv01,
    uint seed,
    float wind_exposure,
    float slope_steepness
) {
    return evalDrySandDuneEnv(uv01, mk_default_eco_traits(seed), wind_exposure, slope_steepness);
}

// 100% backward-compatible entry point for mat_pipe.py and mat_bench.py
MaterialEvalOut evalDrySandDune(float2 uv01, MaterialEcoTraits eco) {
    return evalDrySandDuneEnv(uv01, eco, 0.85f, 0.0f);
}
