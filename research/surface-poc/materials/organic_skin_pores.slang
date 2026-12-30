#pragma once
// =============================================================================
// Bob Procedural Material: Organic Skin Pores & Avian Crest Papillae (F_v2 AAA)
// Dual-mode continuous surface governed by papilla_vs_pore in [0.0, 1.0]:
//   1.0 (default showcase): Avian crest / comb dermal papillae micro-bumps
//   0.0                   : Fine-pored natural skin with 2-scale micro-creases
// License: MIT (100% clean-room implementation, zero external dependencies).
// Targets: Metal MSL/AIR (macOS), Vulkan SPIR-V, D3D12 HLSL SM 6.0 (Windows).
// =============================================================================

#include "../material_kit.slang"

MaterialEcoTraits defaultOrganicSkinPoresEcoTraits(uint seed = 42u) {
    MaterialEcoTraits eco = mk_default_eco_traits(seed);
    eco.wetness    = 0.0f;
    eco.wear       = 0.25f;
    eco.moss_cover = 0.0f;
    eco.dust       = 0.04f;
    eco.scale_m    = 0.90f;
    return eco;
}

static float osp_smax(float a, float b, float k) {
    float h = max(k - abs(a - b), 0.0f) / max(k, 1e-5f);
    return max(a, b) + h * h * k * 0.25f;
}

struct OspDomeField {
    float height;   // [0, 1] smooth hemispherical papilla elevation
    float crown;    // [0, 1] glossy convex dome crown mask
    float valley;   // [0, 1] soft organic inter-papilla crevice mask
    float cell_var; // [0, 1] per-papilla biological pigment/sheen variation
    float cell_hue; // [0, 1] per-papilla vascular hue variation
};

// Jittered, domain-warped hemispherical papilla packing (ZERO regular grid,
// ZERO sharp polygonal Voronoi cracks — soft fleshy saddles via smooth-max).
static OspDomeField osp_eval_papilla_layer(
    float2 uv01, int2 period, uint seed, float smax_k, float size_mod
) {
    int2 per = max(period, int2(2, 2));
    float2 q = frac(uv01) * float2(per);
    int2 base = clamp(int2(floor(q)), int2(0, 0), per - int2(1, 1));
    float2 f = q - float2(base);

    float h_best   = 0.0f;
    float h_raw    = 0.0f;
    float var_best = 0.5f;
    float hue_best = 0.5f;

    for (int dy = -1; dy <= 1; ++dy) {
        for (int dx = -1; dx <= 1; ++dx) {
            int2 cell = mk_wrap_step1_i2(base + int2(dx, dy), per);
            float2 rnd  = mk_hash22(cell, seed);
            float  rnd_r = mk_hash21(cell, seed + 131u);
            float  rnd_h = mk_hash21(cell, seed + 257u);
            float  rnd_e = mk_hash21(cell, seed + 389u);
            float  rnd_c = mk_hash21(cell, seed + 521u);

            // High-jitter organic placement breaks all lattice periodicity
            float2 ctr = float2(float(dx), float(dy)) + lerp(float2(0.05f, 0.05f), float2(0.95f, 0.95f), rnd);
            float2 diff = f - ctr;

            // Mild organic elliptical anisotropy + random orientation (plump round domes)
            float ang = rnd_e * MK_TAU;
            float2 loc = mk_rot2(diff, ang);
            float aspect = lerp(0.84f, 1.18f, rnd.y);
            loc.x *= aspect;

            // Natural diameter diversity (0.4-1.2 mm) modulated by macro anatomy
            float rad = lerp(0.40f, 0.72f, rnd_r) * lerp(0.86f, 1.14f, size_mod);
            float r2 = dot(loc, loc) / max(rad * rad, 1e-4f);
            float u = saturate(1.0f - r2);
            // Plump crisp hemisphere with rounded shoulder and smooth valley fillet
            float amp = lerp(0.62f, 1.18f, rnd_h);
            float dome = amp * u * sqrt(u + 0.05f);

            h_best = osp_smax(h_best, dome, smax_k);
            if (dome > h_raw) {
                h_raw = dome;
                var_best = rnd.x;
                hue_best = rnd_c;
            }
        }
    }

    float h_norm = saturate(h_best * 0.90f);
    OspDomeField res;
    res.height   = h_norm;
    res.crown    = smoothstep(0.46f, 0.92f, h_norm);
    res.valley   = 1.0f - smoothstep(0.04f, 0.44f, h_norm);
    res.cell_var = var_best;
    res.cell_hue = hue_best;
    return res;
}

// Concave jittered micro-dimple / pore layer for Mode 0.0 (fine-pored natural skin).
static float osp_eval_pore_layer(float2 uv01, int2 period, uint seed, out float out_var) {
    int2 per = max(period, int2(2, 2));
    float2 q = frac(uv01) * float2(per);
    int2 base = clamp(int2(floor(q)), int2(0, 0), per - int2(1, 1));
    float2 f = q - float2(base);

    float dimple = 0.0f;
    float var_acc = 0.5f;

    for (int dy = -1; dy <= 1; ++dy) {
        for (int dx = -1; dx <= 1; ++dx) {
            int2 cell = mk_wrap_step1_i2(base + int2(dx, dy), per);
            float2 rnd  = mk_hash22(cell, seed);
            float  rnd_r = mk_hash21(cell, seed + 149u);
            float  rnd_d = mk_hash21(cell, seed + 293u);

            float2 ctr = float2(float(dx), float(dy)) + lerp(float2(0.08f, 0.08f), float2(0.92f, 0.92f), rnd);
            float2 diff = f - ctr;
            float rad = lerp(0.14f, 0.28f, rnd_r);
            float r2 = dot(diff, diff) / max(rad * rad, 1e-4f);
            float pit = exp2(-r2 * 2.20f) * lerp(0.55f, 1.0f, rnd_d);
            if (pit > dimple) {
                dimple = pit;
                var_acc = rnd.x;
            }
        }
    }
    out_var = var_acc;
    return saturate(dimple);
}

static MaterialEvalOut osp_eval_core(float2 uv01, float papilla_vs_pore, MaterialEcoTraits eco) {
    uint s = eco.seed;
    float mode = saturate(mk_finite_safe(papilla_vs_pore, 1.0f));
    float wear = saturate(mk_finite_safe(eco.wear, 0.25f));
    float dust = saturate(mk_finite_safe(eco.dust, 0.04f));

    // 1. Crisp low-strain aperiodic domain warps (zero lattice, zero swirl-stretch)
    float2 uv_macro = mk_domain_warp_tile(uv01, int2(2, 3), 0.042f, s + 11u);
    float2 uv_mid   = mk_domain_warp_tile(uv01, int2(4, 5), 0.016f, s + 29u);
    float2 uv_fine  = mk_domain_warp_tile(uv_mid, int2(11, 13), 0.006f, s + 53u);
    float2 uv_micro = mk_domain_warp_tile(uv_fine, int2(29, 31), 0.0028f, s + 79u);

    // 2. Sculptural macro-folds (3-8 mm anatomical fleshy waves & vascular mottling)
    float macro_swell = mk_fbm_tile(uv_macro, int2(2, 3), 4, 0.52f, s + 101u);
    float mid_swell   = mk_fbm_tile(uv_mid,   int2(5, 6), 3, 0.52f, s + 137u);
    float fold_r1     = mk_ridged_tile(uv_macro, int2(3, 5), 3, 0.48f, s + 163u);
    float fold_r2     = mk_ridged_tile(uv_mid + float2(0.37f, 0.61f), int2(6, 4), 2, 0.46f, s + 191u);
    float macro_crease = saturate(smoothstep(0.68f, 0.93f, fold_r1) * 0.78f
                                + smoothstep(0.72f, 0.95f, fold_r2) * 0.46f);
    float vasc_mottle  = mk_fbm_tile(uv_mid, int2(7, 9), 4, 0.55f, s + 223u);

    // Broadband high-frequency epidermal micro-structure (razor-sharp 2048px detail)
    float epi_wrinkle1 = mk_ridged_tile(uv_fine, int2(67, 83), 3, 0.54f, s + 239u);
    float epi_wrinkle2 = mk_ridged_tile(uv_micro + float2(0.29f, 0.53f), int2(127, 109), 2, 0.52f, s + 251u);
    float epi_wrinkle  = saturate(epi_wrinkle1 * 0.62f + epi_wrinkle2 * 0.38f);
    float micro_grain  = mk_fbm_tile(uv_micro, int2(137, 149), 4, 0.58f, s + 269u);
    float ultra_grain  = mk_vnoise_tile(uv_micro, int2(277, 293), s + 281u);
    float dry_speck    = smoothstep(0.76f, 0.95f, mk_vnoise_tile(uv_micro, int2(211, 227), s + 299u));

    // -------------------------------------------------------------------------
    // MODE 1.0: Avian Crest / Comb Surface (dense multi-scale papillae domes)
    // Incommensurate prime periods crush periodic FFT spikes.
    // -------------------------------------------------------------------------
    OspDomeField pap_lg = osp_eval_papilla_layer(uv_mid,   int2(61, 67), s + 311u, 0.09f, macro_swell);
    OspDomeField pap_md = osp_eval_papilla_layer(uv_fine,  int2(109, 113), s + 353u, 0.11f, mid_swell);
    OspDomeField pap_sm = osp_eval_papilla_layer(uv_micro, int2(193, 199), s + 401u, 0.13f, vasc_mottle);

    // Multi-scale organic packing: plump primary domes + crisp interstitial bumps
    float pap_comb = osp_smax(pap_lg.height * 0.95f, pap_md.height * 0.72f, 0.12f);
    pap_comb = osp_smax(pap_comb, pap_sm.height * 0.46f, 0.10f);

    float pap_crown  = smoothstep(0.38f, 0.87f, pap_comb) * (1.0f - macro_crease * 0.46f);
    float pap_valley = saturate((1.0f - smoothstep(0.05f, 0.46f, pap_comb)) * 0.92f + macro_crease * 0.64f);
    float pap_var    = saturate(pap_lg.cell_var * 0.50f + pap_md.cell_var * 0.34f + vasc_mottle * 0.16f);
    float pap_hue    = saturate(pap_lg.cell_hue * 0.65f + pap_md.cell_hue * 0.35f);

    // Crisp tactile relief: sculptural macro-folds + sharp hemispherical papillae + epidermal micro-grain
    float h_pap_mm = (macro_swell - 0.5f) * 4.50f
                   + (mid_swell   - 0.5f) * 1.95f
                   - macro_crease * 2.20f
                   + (pap_comb - 0.42f) * 4.15f
                   + (epi_wrinkle - 0.5f) * 0.62f * (0.45f + 0.55f * pap_crown)
                   + (micro_grain - 0.5f) * 0.54f
                   + (ultra_grain - 0.5f) * 0.28f;

    // Rich warm scarlet-crimson vascular comb albedo (strong tonal depth + pale crown sheen)
    float3 comb_crevice = float3(0.028f, 0.0028f, 0.0020f); // deep velvety burgundy-crimson pocket
    float3 comb_mid     = float3(0.335f, 0.024f, 0.013f);   // rich saturated scarlet flesh
    float3 comb_crown   = float3(0.545f, 0.078f, 0.050f);   // bright translucent scarlet crown
    float3 comb_tip     = float3(0.790f, 0.305f, 0.255f);   // pale pinkish-coral vascular/specular apex
    float3 comb_deep    = float3(0.150f, 0.010f, 0.007f);   // deeper carmine vascular patch

    float3 alb_pap = lerp(comb_crevice, comb_mid, smoothstep(0.04f, 0.50f, pap_comb));
    alb_pap = lerp(alb_pap, comb_crown, pap_crown * 0.88f);
    // Subtle pale crown highlight + dry micro-keratin sheen on exposed dome tops
    float tip_mask = smoothstep(0.62f, 0.92f, pap_comb) * (0.50f + 0.50f * macro_swell);
    float pale_sheen = saturate(tip_mask * (0.48f + 0.32f * wear) + dry_speck * pap_crown * 0.44f);
    alb_pap = lerp(alb_pap, comb_tip, pale_sheen * 0.62f);
    // Vascular mottling, macro-fold tonal modeling & per-papilla hue shift
    alb_pap = lerp(alb_pap, comb_deep, smoothstep(0.44f, 0.80f, vasc_mottle) * 0.48f);
    alb_pap *= lerp(0.86f, 1.16f, macro_swell);
    alb_pap *= lerp(float3(0.92f, 0.86f, 0.88f), float3(1.10f, 1.06f, 0.96f), pap_hue);
    alb_pap *= lerp(0.76f, 1.26f, pap_var);
    alb_pap *= lerp(0.82f, 1.18f, micro_grain);
    alb_pap *= lerp(0.86f, 1.12f, epi_wrinkle);
    // Warm subsurface wrap glow in crevices (rich crimson, never gray/black)
    alb_pap += float3(0.020f, 0.002f, 0.0015f) * pap_valley * (0.45f + 0.55f * macro_swell);
    alb_pap *= lerp(1.0f, 0.46f, macro_crease * 0.70f);

    // Roughness: crisp glossy crowns [0.28, 0.46] vs matte-satin crevices [0.58, 0.72]
    float pap_r_crown  = lerp(0.40f, 0.28f, saturate(pap_crown * 0.88f + tip_mask * 0.44f));
    pap_r_crown       += (micro_grain - 0.5f) * 0.07f + dry_speck * 0.08f;
    float pap_r_valley = lerp(0.58f, 0.72f, saturate(macro_crease * 0.55f + (1.0f - vasc_mottle) * 0.45f));
    float rough_pap    = lerp(pap_r_crown, pap_r_valley, smoothstep(0.16f, 0.80f, pap_valley));
    rough_pap          = clamp(rough_pap, 0.28f, 0.72f);

    // Sculptural contact AO in inter-papilla pockets + macro-folds (warm SSS floor)
    float ao_pap  = clamp(1.0f - pap_valley * 0.62f - macro_crease * 0.30f, 0.20f, 1.0f);
    float cav_pap = saturate(pap_valley * 0.84f + macro_crease * 0.60f);

    // -------------------------------------------------------------------------
    // MODE 0.0: Fine-Pored Natural Surface (micro-dimples + 2-scale micro-creases)
    // -------------------------------------------------------------------------
    float pv1 = 0.5f, pv2 = 0.5f;
    float pore_pri = osp_eval_pore_layer(uv_fine,  int2(47, 53), s + 461u, pv1);
    float pore_sec = osp_eval_pore_layer(uv_micro, int2(89, 97), s + 503u, pv2);
    float pore_mask = saturate(max(pore_pri, pore_sec * 0.68f));

    // 2-scale delicate criss-crossing dermal micro-creases (Langer's lines)
    float cr_s1a = mk_ridged_tile(uv_fine, int2(19, 31), 2, 0.48f, s + 547u);
    float cr_s1b = mk_ridged_tile(uv_fine + float2(0.41f, 0.23f), int2(29, 17), 2, 0.48f, s + 587u);
    float cr_s2  = mk_ridged_tile(uv_micro, int2(43, 53), 2, 0.50f, s + 619u);
    float micro_crease = saturate(
        smoothstep(0.75f, 0.96f, cr_s1a) * 0.55f +
        smoothstep(0.77f, 0.96f, cr_s1b) * 0.45f +
        smoothstep(0.79f, 0.97f, cr_s2)  * 0.35f
    );

    float h_pore_mm = (macro_swell - 0.5f) * 2.40f
                    + (mid_swell   - 0.5f) * 0.85f
                    - pore_pri * 1.15f
                    - pore_sec * 0.55f
                    - micro_crease * 0.65f
                    + (micro_grain - 0.5f) * 0.26f
                    + (ultra_grain - 0.5f) * 0.12f;

    // Natural warm fine-pored dermal albedo with warm subsurface wrap
    float3 skin_base   = float3(0.420f, 0.245f, 0.175f);
    float3 skin_high   = float3(0.525f, 0.332f, 0.248f);
    float3 skin_pore   = float3(0.265f, 0.125f, 0.088f);
    float3 skin_flush  = float3(0.460f, 0.205f, 0.150f);

    float3 alb_pore = lerp(skin_base, skin_high, smoothstep(0.35f, 0.85f, macro_swell) * 0.65f);
    alb_pore = lerp(alb_pore, skin_flush, smoothstep(0.45f, 0.82f, vasc_mottle) * 0.38f);
    alb_pore = lerp(alb_pore, skin_pore, saturate(pore_mask * 0.74f + micro_crease * 0.48f));
    alb_pore *= lerp(0.92f, 1.08f, micro_grain);
    alb_pore += float3(0.018f, 0.006f, 0.004f) * pore_mask;

    // Soft satin sheen [0.38, 0.58]
    float rough_pore = lerp(0.39f, 0.56f, saturate(pore_mask * 0.65f + micro_crease * 0.45f + (1.0f - macro_swell) * 0.25f));
    rough_pore += (micro_grain - 0.5f) * 0.05f;
    rough_pore  = clamp(rough_pore, 0.38f, 0.58f);

    float ao_pore  = clamp(1.0f - pore_mask * 0.30f - micro_crease * 0.16f, 0.58f, 1.0f);
    float cav_pore = saturate(pore_mask * 0.70f + micro_crease * 0.48f);

    // -------------------------------------------------------------------------
    // Continuous Mode Blend + Dust / Porous Wetting
    // -------------------------------------------------------------------------
    float3 alb_final = lerp(alb_pore, alb_pap, mode);
    float3 col_dust  = float3(0.240f, 0.195f, 0.155f);
    float  cav_final = lerp(cav_pore, cav_pap, mode);
    alb_final = lerp(alb_final, col_dust, dust * cav_final * 0.18f);

    MaterialEvalOut o = mk_zero_eval_out();
    o.height_mm = lerp(h_pore_mm, h_pap_mm, mode);
    o.albedo    = alb_final;
    o.roughness = lerp(rough_pore, rough_pap, mode);
    o.metallic  = 0.0f;
    o.ao        = lerp(ao_pore, ao_pap, mode);
    o.cavity    = cav_final;
    o.porosity  = lerp(0.42f, 0.36f, mode);
    mk_apply_porosity(o, eco.wetness);
    return mk_clamp_pbr(o);
}

MaterialEvalOut evalOrganicSkinPores(float2 uv, MaterialEcoTraits eco) {
    return osp_eval_core(uv, 1.0f, eco);
}

MaterialEvalOut evalOrganicSkinPores(float2 uv, uint seed) {
    return osp_eval_core(uv, 1.0f, defaultOrganicSkinPoresEcoTraits(seed));
}

MaterialEvalOut evalOrganicSkinPoresMode(float2 uv, float papilla_vs_pore, uint seed) {
    return osp_eval_core(uv, papilla_vs_pore, defaultOrganicSkinPoresEcoTraits(seed));
}
