// =============================================================================
// Bob Express Material Factory (F_v2): Weathered Brushed Steel & Forged Iron
// License: MIT (100% clean-room procedural, zero external textures).
// Use cases: interiors, door handles, luminaires, armor, wrought iron plates.
//
// Physical PBR Contract:
//   - Clean brushed/forged steel: metallic in [0.92, 1.00], roughness in [0.22, 0.42]
//   - Crevice rust/oxide patina:  metallic == 0.00,         roughness in [0.80, 0.92]
//   - Razor-sharp oxide boundary (zero dirty mid-metallic mush outside border).
//   - 2048px crisp directional brush scratches, fine forged hammer dimples,
//     dark mill-scale mottling, and discrete matte rust patina in crevices.
// =============================================================================

#include "../material_kit.slang"

MaterialEcoTraits defaultMetalWeatheredEcoTraits(uint seed = 42u) {
    MaterialEcoTraits eco = mk_default_eco_traits(seed);
    eco.wetness    = 0.0f;
    eco.wear       = 0.42f;
    eco.moss_cover = 0.0f;
    eco.dust       = 0.22f;
    eco.scale_m    = 0.60f;
    return eco;
}

MaterialEvalOut evalMetalWeathered(float2 uv01, MaterialEcoTraits eco) {
    uint s = eco.seed;
    float wear = saturate(mk_finite_safe(eco.wear, 0.42f));
    float dust = saturate(mk_finite_safe(eco.dust, 0.22f));

    // 1. Crisp forged hammer peen dimples (1.5-3.5 cm scale at closeup, ZERO Voronoi web)
    float2 uv_w1 = mk_domain_warp_tile(uv01, int2(6, 6), 0.024f, s + 11u);
    float2 uv_w2 = mk_domain_warp_tile(uv01, int2(14, 14), 0.012f, s + 29u);
    MkCushionResult hm_macro = mk_cushion_mounds_tile(uv_w1, int2(12, 12), s + 43u);
    MkCushionResult hm_meso  = mk_cushion_mounds_tile(uv_w2, int2(22, 22), s + 61u);
    float macro_roll = mk_fbm_tile(uv_w1, int2(5, 5), 4, 0.54f, s + 79u) - 0.5f;

    float dimple_hollow = saturate((1.0f - hm_macro.height) * 0.58f + (1.0f - hm_meso.height) * 0.42f);
    float dimple_ridge  = smoothstep(0.45f, 0.88f, hm_macro.height * 0.58f + hm_meso.height * 0.42f);
    float hammer_h = (0.48f - dimple_hollow) * 3.40f + dimple_ridge * 1.10f + macro_roll * 1.40f;

    // 2. Crisp forging mill-scale & fine corrosion micro-pitting
    float mill_scale = mk_fbm_tile(uv_w1, int2(12, 12), 4, 0.58f, s + 103u);
    float pit_mid    = mk_fbm_tile(uv_w2, int2(28, 28), 4, 0.58f, s + 131u);
    float pit_fine   = mk_ridged_tile(uv01, int2(56, 56), 3, 0.55f, s + 157u);
    float micro_pit  = smoothstep(0.50f, 0.84f, 1.0f - pit_mid * 0.70f - (1.0f - pit_fine) * 0.30f);

    // 3. Crisp 2048px directional brushed steel micro-scratches (organically varied -> zero FFT spike)
    float2 uv_b = mk_domain_warp_tile(uv01, int2(7, 7), 0.010f, s + 191u);
    float b_fine = mk_fbm_tile(uv_b, int2(32, 340), 3, 0.55f, s + 211u);
    float b_med  = mk_fbm_tile(uv_b, int2(16, 150), 2, 0.52f, s + 239u);
    float b_env  = smoothstep(0.18f, 0.84f, mk_fbm_tile(uv_w1, int2(6, 6), 3, 0.52f, s + 263u));
    float brush_sig = ((b_fine - 0.5f) * 0.65f + (b_med - 0.5f) * 0.35f) * (0.48f + 0.52f * b_env);

    // Crisp multi-angle wear scratches (bright metallic hairline gouges)
    float2 uv_s1 = frac(float2(uv_b.x, uv_b.y + uv_b.x * 1.0f));
    float2 uv_s2 = frac(float2(uv_b.x + uv_b.y * 1.0f, uv_b.y));
    float sc1 = smoothstep(0.86f, 0.975f, mk_ridged_tile(uv_s1, int2(16, 160), 2, 0.48f, s + 311u));
    float sc2 = smoothstep(0.88f, 0.980f, mk_ridged_tile(uv_s2, int2(145, 14), 2, 0.48f, s + 347u));
    float wear_scratch = saturate((sc1 * 0.85f + sc2 * 0.65f) * (0.45f + 0.55f * wear));

    // 4. Discrete granular matte rust patina nestled in hammer crevices & corrosion pockets
    float rust_macro  = mk_fbm_tile(uv_w1, int2(8, 8), 4, 0.56f, s + 383u);
    float rust_flakes = mk_fbm_tile(uv_w2, int2(42, 42), 4, 0.62f, s + 419u);
    float rust_detail = mk_ridged_tile(uv01, int2(88, 88), 3, 0.56f, s + 449u);

    float cavity_raw = saturate(dimple_hollow * 0.56f + micro_pit * 0.46f + (1.0f - mill_scale) * 0.18f);
    float rust_drive = dimple_hollow * 0.42f + micro_pit * 0.28f + rust_macro * 0.24f
                     + rust_flakes * 0.24f + rust_detail * 0.10f + dust * 0.08f - 0.17f;

    // Razor-sharp PBR boundary [0.435, 0.449] -> ZERO dirty intermediate metallic!
    float rust_mask  = smoothstep(0.435f, 0.449f, rust_drive);
    float rust_core  = smoothstep(0.449f, 0.660f, rust_drive);
    float rust_pit   = smoothstep(0.360f, 0.550f, rust_drive);
    float rust_stain = smoothstep(0.350f, 0.438f, rust_drive) * (1.0f - rust_mask);

    // 5. Metric height (mm): crisp forged steel facets + fine brush grooves + recessed granular rust
    float h_steel = hammer_h + brush_sig * 0.62f - micro_pit * 0.95f - wear_scratch * 0.68f;
    float h_rust  = (rust_flakes - 0.5f) * 0.95f + (rust_detail - 0.45f) * 0.65f;
    float height_mm = h_steel - rust_pit * 0.85f + rust_pit * h_rust;

    // 6. High-contrast physically-based linear albedo
    // Deep forged charcoal-iron valleys -> cool gunmetal -> bright brushed steel highlights
    float3 mill_dark    = float3(0.024f, 0.027f, 0.033f);
    float3 forged_iron  = float3(0.105f, 0.115f, 0.132f);
    float3 brushed_mid  = float3(0.275f, 0.292f, 0.320f);
    float3 steel_glint  = float3(0.580f, 0.602f, 0.640f);

    float metal_tone = saturate(0.24f + dimple_ridge * 0.44f + (mill_scale - 0.48f) * 0.40f
                              + brush_sig * 0.52f - dimple_hollow * 0.36f - micro_pit * 0.32f + wear * 0.15f);
    float3 metal_alb = lerp(mill_dark, forged_iron, smoothstep(0.04f, 0.34f, metal_tone));
    metal_alb = lerp(metal_alb, brushed_mid, smoothstep(0.32f, 0.68f, metal_tone));
    metal_alb = lerp(metal_alb, steel_glint, smoothstep(0.66f, 0.95f, metal_tone + wear_scratch * 0.72f));
    metal_alb = lerp(metal_alb, metal_alb * float3(0.56f, 0.47f, 0.41f), rust_stain * 0.70f);

    // Rich dark earthy ferric oxide / matte rust patina in crevices
    float3 rust_umber  = float3(0.042f, 0.016f, 0.008f);
    float3 rust_oxide  = float3(0.142f, 0.048f, 0.017f);
    float3 rust_ochre  = float3(0.255f, 0.098f, 0.032f);
    float rust_var     = saturate(rust_flakes * 0.55f + rust_detail * 0.45f);
    float3 rust_alb    = lerp(rust_umber, rust_oxide, smoothstep(0.15f, 0.64f, rust_var));
    rust_alb = lerp(rust_alb, rust_ochre, smoothstep(0.64f, 0.92f, rust_var) * (1.0f - rust_core * 0.35f));

    float3 albedo = lerp(metal_alb, rust_alb, rust_mask);

    // 7. Strict PBR metallic & roughness contract
    // Clean metal: metallic in [0.92, 1.00], roughness in [0.22, 0.42]
    // Oxide/rust:  metallic == 0.00,         roughness in [0.80, 0.92]
    float metal_r = lerp(0.39f, 0.22f, saturate(metal_tone * 0.84f + wear_scratch * 0.45f));
    metal_r       = clamp(metal_r + (0.5f - b_fine) * 0.03f + rust_stain * 0.02f, 0.22f, 0.395f);
    float metal_m = clamp(lerp(0.925f, 1.00f, saturate(metal_tone * 0.85f + wear_scratch * 0.35f)), 0.92f, 1.00f);

    float rust_r  = clamp(lerp(0.81f, 0.92f, rust_var * 0.60f + rust_core * 0.40f), 0.80f, 0.92f);

    float roughness = lerp(metal_r, rust_r, rust_mask);
    float metallic  = lerp(metal_m, 0.0f, rust_mask);

    // 8. Micro AO, cavity & porosity
    float cavity = saturate(cavity_raw * 0.65f + rust_mask * 0.35f + wear_scratch * 0.20f);
    float ao     = saturate(1.0f - dimple_hollow * 0.34f - micro_pit * 0.26f - rust_core * 0.40f - wear_scratch * 0.14f);

    MaterialEvalOut o = mk_zero_eval_out();
    o.height_mm = height_mm;
    o.albedo    = albedo;
    o.roughness = roughness;
    o.metallic  = metallic;
    o.ao        = ao;
    o.cavity    = cavity;
    o.porosity  = lerp(0.05f, 0.76f, rust_mask);
    mk_apply_porosity(o, eco.wetness);
    return mk_clamp_pbr(o);
}
