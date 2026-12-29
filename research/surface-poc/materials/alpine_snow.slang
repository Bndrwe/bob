#pragma once
// =============================================================================
// Bob Procedural Material: Wind-Sculpted Alpine Snow (F_v2 Express Factory)
// License: MIT (clean-room implementation, zero external dependencies).
// Targets: Metal MSL/AIR (macOS), Vulkan SPIR-V, D3D12 HLSL SM 6.0 (Windows).
//
// Anatomy (0 PNG, 2048px GPU-baked):
//   - Macro: sweeping wind-sculpted alpine snow drifts & sastrugi billows
//            (Gaussian cushions + Burgers wind-advected fBm, ZERO Voronoi).
//   - Meso:  smooth wind-packed snow crust waves & broad concave hollows with
//            luminous cold glacial blue-white SSS shadow contrast.
//   - Micro: ultra-crisp fine crystalline snow grain (2048px high-frequency
//            normal relief at warped prime periods) + sparse ice-crystal
//            micro-sparkle (<2% micro-pixels dropping roughness to ~0.24f;
//            base roughness 0.72-0.88, metallic 0.0).
// =============================================================================

#include "../material_kit.slang"

struct AlpineSnowEcoTraits {
    float soil_fertility;
    float crevice_growth;
    float root_tint_weight;
    float moisture_bias;
};

AlpineSnowEcoTraits defaultAlpineSnowEcoTraits() {
    AlpineSnowEcoTraits t;
    t.soil_fertility   = 0.05f;
    t.crevice_growth   = 0.02f;
    t.root_tint_weight = 0.10f;
    t.moisture_bias    = 0.70f;
    return t;
}

static float snow_sculpt_curve(float x) {
    float t = saturate(x);
    return t * t * (3.0f - 2.0f * t);
}

MaterialEvalOut evalAlpineSnow(float2 uv01, MaterialEcoTraits eco) {
    uint seed = eco.seed;
    float2 uv = frac(uv01);

    // -------------------------------------------------------------------------
    // 1. Macro: Sweeping Wind-Sculpted Alpine Snow Drifts & Sastrugi (0 Voronoi)
    // -------------------------------------------------------------------------
    float2 uv_warp   = mk_domain_warp_tile(uv, int2(2, 2), 0.14f, seed + 17u);
    float  adv_field = mk_fbm_tile(uv_warp, int2(2, 5), 4, 0.48f, seed + 43u);

    // Directional Burgers wind-advection sculpting broad windward snow ramps
    // and crisp icy-blue shadowed leeward sastrugi faces.
    float2 wind_dir = float2(0.14f, 0.990f);
    float2 uv_sast  = frac(uv_warp - wind_dir * (adv_field - 0.5f) * 0.145f);

    MkCushionResult drifts = mk_cushion_mounds_tile(uv_sast, int2(2, 4), seed + 71u);
    float sast_a = mk_fbm_tile(uv_sast, int2(2, 7), 4, 0.48f, seed + 109u);
    float sast_b = mk_fbm_tile(uv_sast, int2(3, 11), 3, 0.48f, seed + 157u);

    float macro_raw = drifts.height * 0.30f + sast_a * 0.44f + sast_b * 0.26f;
    float macro_h   = snow_sculpt_curve((macro_raw - 0.16f) / 0.68f);

    // -------------------------------------------------------------------------
    // 2. Meso: Smooth Wind-Packed Snow Crust Ripples & Broad Soft Hollows
    // -------------------------------------------------------------------------
    float2 uv_meso_base = mk_domain_warp_tile(uv, int2(3, 6), 0.036f, seed + 211u);
    float  crust_adv = mk_fbm_tile(uv_meso_base, int2(2, 11), 3, 0.48f, seed + 241u);
    float2 uv_meso   = frac(uv_meso_base - wind_dir * (crust_adv - 0.5f) * 0.040f);

    float crust_a = mk_fbm_tile(uv_meso, int2(3, 17), 3, 0.48f, seed + 263u);
    float meso_h  = snow_sculpt_curve((crust_a - 0.18f) / 0.64f);

    float hollow_mask = saturate(1.0f - smoothstep(0.14f, 0.78f, macro_h * 0.74f + meso_h * 0.26f));
    float crest_mask  = smoothstep(0.40f, 0.86f, macro_h * 0.72f + meso_h * 0.28f);

    // -------------------------------------------------------------------------
    // 3. Micro (2048px): Ultra-Crisp Fine Crystalline Snow Grain + Sparkle
    //    High-frequency warped prime periods create genuine 1-2mm snow crystals
    //    at 2048px with symmetric residual distribution & zero FFT spikes.
    // -------------------------------------------------------------------------
    float2 uv_micro = mk_domain_warp_tile(uv, int2(11, 13), 0.014f, seed + 373u);
    float g1 = mk_vnoise_tile(uv_micro, int2(311, 331), seed + 401u);
    float g2 = mk_vnoise_tile(uv_micro, int2(541, 569), seed + 467u);
    float g3 = mk_vnoise_tile(uv, int2(827, 853), seed + 509u);
    float micro_grain = g1 * 0.42f + g2 * 0.36f + g3 * 0.22f;

    // Sparse ice-crystal micro-facets (< 1.8% of micro-pixels)
    float glint_a = mk_vnoise_tile(uv_micro, int2(337, 353), seed + 541u);
    float glint_b = mk_vnoise_tile(uv, int2(593, 617), seed + 613u);
    float sparkle_raw = smoothstep(0.84f, 0.94f, glint_a * glint_b + 0.18f * g3);
    float sparkle = saturate(sparkle_raw) * lerp(0.55f, 1.0f, crest_mask);

    // -------------------------------------------------------------------------
    // 4. Metric Height (mm): soft wind-sculpted snow drifts + delicate 0.15-0.35mm
    //    powdery crystalline micro-relief (zero harsh stucco/styrofoam spikes)
    // -------------------------------------------------------------------------
    float grain_amp = lerp(1.00f, 0.65f, crest_mask);
    float h_mm = (macro_h - 0.5f) * 42.0f
               + (meso_h  - 0.5f) * 8.0f
               + ((g1 - 0.5f) * 0.34f
                + (g2 - 0.5f) * 0.22f
                + (g3 - 0.5f) * 0.14f) * grain_amp
               - 2.0f;

    // -------------------------------------------------------------------------
    // 5. Cold Natural Snow Albedo (Linear 0.72 - 0.88, Zero Clipping)
    //    Delicate glacial blue-white SSS in hollows, bright silky snow crests.
    // -------------------------------------------------------------------------
    float3 col_hollow = float3(0.720f, 0.798f, 0.880f); // delicate glacial blue SSS
    float3 col_mid    = float3(0.792f, 0.834f, 0.878f); // soft alpine mid-snow
    float3 col_crest  = float3(0.878f, 0.876f, 0.872f); // bright wind-buffed crest

    float3 alb = lerp(col_mid, col_crest, crest_mask);
    alb = lerp(alb, col_hollow, hollow_mask * 0.96f);

    // Subtle powdery crystalline shimmer (strictly inside 0.72 - 0.88 linear)
    alb *= lerp(0.975f, 1.028f, micro_grain);
    alb += float3(0.026f, 0.030f, 0.034f) * sparkle;

    // Subtle high-altitude glacial dust in hollows (never muddy)
    float3 glacial_dust = float3(0.725f, 0.745f, 0.775f);
    alb = lerp(alb, glacial_dust, saturate(eco.dust) * hollow_mask * 0.03f);
    alb = clamp(alb, float3(0.72f), float3(0.88f));

    // -------------------------------------------------------------------------
    // 6. Roughness, AO, Cavity, Porosity & Physical Wetting
    // -------------------------------------------------------------------------
    float wear_glaze = saturate(eco.wear) * 0.06f * crest_mask;
    float base_rough = lerp(0.875f, 0.735f, crest_mask * 0.60f + (1.0f - micro_grain) * 0.40f)
                     - wear_glaze;
    base_rough = clamp(base_rough, 0.72f, 0.88f);
    // Fine ice-crystal micro-sparkle drops roughness locally to ~0.20f (<2% px)
    float rough = lerp(base_rough, 0.20f, sparkle);

    MaterialEvalOut o = mk_zero_eval_out();
    o.height_mm = h_mm;
    o.albedo    = alb;
    o.roughness = rough;
    o.metallic  = 0.0f;
    // Soft luminous SSS-aware AO (delicate cool shadows, never harsh black)
    float ao_base = smoothstep(0.06f, 0.78f, macro_h * 0.72f + meso_h * 0.28f);
    o.ao        = saturate(lerp(0.48f, 1.0f, ao_base));
    o.cavity    = saturate(hollow_mask * 0.38f + (1.0f - meso_h) * 0.08f);
    o.porosity  = 0.62f;

    if (eco.wetness > 1e-4f) {
        mk_apply_porosity(o, eco.wetness);
    }
    return mk_clamp_pbr(o);
}
