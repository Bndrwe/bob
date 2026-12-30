#pragma once
// =============================================================================
// Bob Procedural Material: Imbricated Keratinized Scales (F_v2 Express AAA)
// Styles: 0 = avian_tarsus (rooster/chicken leg scutes), 1 = reptile, 2 = fish
// License: MIT (100% clean-room implementation, zero external dependencies).
// Targets: Metal MSL/AIR (macOS), Vulkan SPIR-V, D3D12 HLSL SM 6.0 (Windows).
// =============================================================================

#include "../material_kit.slang"

MaterialEcoTraits defaultScalesImbricatedEcoTraits(uint seed = 42u) {
    MaterialEcoTraits eco = mk_default_eco_traits(seed);
    eco.wetness    = 0.0f;
    eco.wear       = 0.38f;
    eco.moss_cover = 0.0f;
    eco.dust       = 0.12f;
    eco.scale_m    = 0.90f;
    return eco;
}

// Organic scale silhouette SDF (positive inside scale, 0 at free rim).
// loc.y > 0 points toward the overhanging free distal lip; loc.y < 0 is tucked proximal base.
static float si_scale_sdf(float2 loc, uint style_id, float arch_var, float lip_notch) {
    float ax = abs(loc.x);
    if (style_id == 0u) {
        // Avian tarsus scute: tightly packed broad rounded-arch shield plate (real bird leg)
        float y_n = loc.y;
        float half_w = lerp(0.98f, 0.76f, smoothstep(-0.20f, 0.85f, y_n));
        float x_norm = ax / max(half_w, 0.2f);
        float arch   = (0.30f + 0.12f * arch_var) * saturate(1.0f - x_norm * x_norm);
        float y_lip  = 0.52f + arch + lip_notch;
        float y_base = -0.82f;
        float dx = ax - half_w;
        float dy = max(y_n - y_lip, y_base - y_n);
        float rad = 0.28f;
        float2 q = max(float2(dx, dy) + float2(rad, rad), float2(0.0f, 0.0f));
        float d_out = length(q) + min(max(dx + rad, dy + rad), 0.0f) - rad;
        return -d_out;
    } else if (style_id == 1u) {
        // Reptile scale: overlapping oval-teardrop keeled keratin plate
        float y_shift = loc.y - 0.04f;
        float half_w = lerp(0.90f, 0.36f, smoothstep(-0.25f, 0.88f, y_shift));
        float nx = ax / max(half_w, 0.18f);
        float ny = (y_shift - 0.02f) / (0.84f + 0.08f * arch_var);
        float r = sqrt(nx * nx * 0.90f + ny * ny + 0.10f * nx * max(ny, 0.0f));
        return (1.0f - r) * 0.68f + lip_notch * 0.75f;
    } else {
        // Fish cycloid scale: smooth semicircular overlapping fan
        float y_shift = loc.y + 0.06f;
        float r = length(float2(ax * 0.98f, y_shift * (0.90f - 0.06f * arch_var)));
        return (0.84f - r) + lip_notch * 0.55f;
    }
}

struct SiWinner {
    float  height_mm;     // winning scale elevation in mm
    float  d_edge;        // signed distance inside winning scale (>0 inside)
    float  lip_mask;      // [0, 1] thick free distal rim highlight mask
    float  crevice_mask;  // [0, 1] dark flexible skin hinge / inter-scale crevice
    float  under_shadow;  // [0, 1] contact occlusion cast by upstream overhanging lip
    float  crown_mask;    // [0, 1] convex center of scale (waxy keratin sheen zone)
    float  wear_tip;      // [0, 1] distal tip abrasion / micro-wear zone
    float  striation;     // [0, 1] edge-parallel keratin growth striations
    float  keel;          // [0, 1] central longitudinal keel (reptile)
    float2 cell_rnd;      // deterministic per-scale variation
    float  cell_hue;      // per-scale organic pigment shift
};

static SiWinner si_eval_shingles(float2 uv_flow, int2 grid, uint seed, uint style_id, float macro_warp_val) {
    // Balanced biological domain warp: organic limb contours without over-stretching scutes
    float2 uv_w = mk_domain_warp_tile(uv_flow, int2(2, 2), 0.078f, seed + 13u);
    uv_w = mk_domain_warp_tile(uv_w, int2(4, 4), 0.032f, seed + 37u);
    uv_w = mk_domain_warp_tile(uv_w, int2(9, 9), 0.011f, seed + 59u);

    float2 fgrid = float2(grid);
    float2 q = frac(uv_w) * fgrid;
    int base_y = clamp(int(floor(q.y)), 0, grid.y - 1);
    float fy = q.y - float(base_y);

    // Organic edge undulation & micro-chipping along keratin free rim
    float edge_n1 = mk_fbm_tile(uv_w, grid * 3, 3, 0.52f, seed + 71u) * 2.0f - 1.0f;
    float edge_n2 = mk_vnoise_tile(uv_w, grid * 9, seed + 109u) * 2.0f - 1.0f;
    float lip_notch = edge_n1 * 0.080f + edge_n2 * 0.034f;

    float best_prio   = -1e9f;
    int   best_dy     = 99;
    float best_h      = -3.4f;
    float second_h    = -3.6f;
    float best_dedge  = -1.0f;
    float best_lip    = 0.0f;
    float best_crown  = 0.0f;
    float best_tip    = 0.0f;
    float best_stria  = 0.5f;
    float best_keel   = 0.0f;
    float2 best_rnd   = float2(0.5f, 0.5f);
    float best_hue    = 0.5f;

    float up_shadow_m2 = 0.0f;
    float up_shadow_m1 = 0.0f;
    float up_shadow_0  = 0.0f;
    float seam_contact = 0.0f;

    // Strictly periodic, zero-clipping 4x3 staggered shingle neighborhood (dy in -2..1)
    for (int dy = -2; dy <= 1; ++dy) {
        int row_w = mk_wrap_i(base_y + dy, grid.y);
        float row_stagger = ((row_w & 1) != 0) ? 0.50f : 0.0f;
        float row_drift   = (mk_hash21(int2(row_w, 7), seed + 151u) - 0.5f) * 0.42f;
        float qx_row      = q.x - row_stagger - row_drift;
        int base_x        = int(floor(qx_row));
        float fx_row      = qx_row - float(base_x);

        for (int dx = -1; dx <= 1; ++dx) {
            int col_w = mk_wrap_i(base_x + dx, grid.x);
            int2 cid = int2(col_w, row_w);

            float2 rnd  = mk_hash22(cid, seed + 193u);
            float  rnd3 = mk_hash21(cid, seed + 257u);
            float  rnd4 = mk_hash21(cid, seed + 311u);

            float cx = float(dx) + 0.5f + (rnd.x - 0.5f) * 0.28f;
            float cy = float(dy) + 0.5f + (rnd.y - 0.5f) * 0.22f;
            float2 diff = float2(fx_row - cx, fy - cy);

            // Organic per-scale tilt & natural width/length irregularity (zero uniform grid)
            float tilt = (rnd3 - 0.5f) * 0.26f;
            float2 loc = mk_rot2(diff, tilt);
            float sx = lerp(0.80f, 1.24f, rnd.x);
            float sy = lerp(0.84f, 1.20f, rnd.y);
            loc = float2(loc.x * (1.56f / sx), loc.y * (1.16f / sy));

            float d_edge = si_scale_sdf(loc, style_id, rnd4, lip_notch);

            // Smooth contact shadow cast downstream of any overhanging free distal lip
            if (d_edge > -0.44f && d_edge <= 0.04f && loc.y > 0.02f) {
                float sh = smoothstep(-0.42f, 0.02f, d_edge);
                if (dy == -2) up_shadow_m2 = max(up_shadow_m2, sh);
                else if (dy == -1) up_shadow_m1 = max(up_shadow_m1, sh);
                else if (dy == 0)  up_shadow_0  = max(up_shadow_0, sh);
            }
            if (d_edge > -0.10f && d_edge <= 0.08f) {
                seam_contact = max(seam_contact, 1.0f - abs(d_edge) / 0.10f);
            }

            if (d_edge > 0.0f) {
                float ramp = smoothstep(-0.74f, 0.58f, loc.y);
                float rim_w = (style_id == 0u) ? 0.26f : ((style_id == 1u) ? 0.22f : 0.16f);
                float bevel = smoothstep(0.0f, rim_w, d_edge);
                float bevel_round = sqrt(saturate(bevel * (2.0f - bevel)));
                float r2 = dot(loc * float2(0.74f, 0.64f), loc * float2(0.74f, 0.64f));
                float dome = sqrt(saturate(1.0f - r2));

                float keel_h = 0.0f;
                if (style_id == 1u) {
                    float k_line = saturate(1.0f - abs(loc.x) * 3.8f);
                    keel_h = k_line * k_line * smoothstep(-0.45f, 0.45f, loc.y) * bevel;
                }

                // Crisp edge-parallel keratin growth striations (organic non-uniform ridges)
                float stria_freq = (style_id == 2u) ? 36.0f : 26.0f;
                float stria_phase = d_edge * stria_freq + (rnd4 * MK_TAU) + edge_n1 * 2.6f;
                float stria_wave = 0.5f + 0.5f * sin(stria_phase);
                float stria_sharp = stria_wave * stria_wave;
                float stria_env = smoothstep(0.02f, 0.15f, d_edge) * smoothstep(0.80f, 0.16f, d_edge);

                float step_mm = (style_id == 0u) ? 3.25f : ((style_id == 1u) ? 2.75f : 1.70f);
                float cell_h_var = lerp(0.80f, 1.20f, rnd3);

                float h_mm = -3.15f
                           + step_mm * cell_h_var * bevel_round * (0.40f + 0.60f * ramp)
                           + dome * ((style_id == 0u) ? 1.45f : 1.00f) * bevel
                           + keel_h * 0.95f
                           + (stria_sharp - 0.5f) * ((style_id == 2u) ? 0.22f : 0.42f) * stria_env;

                float prio = float(-dy) * 10.0f + bevel * 1.8f + rnd3 * 0.12f;
                if (prio > best_prio) {
                    second_h   = best_h;
                    best_prio  = prio;
                    best_dy    = dy;
                    best_h     = h_mm;
                    best_dedge = d_edge;
                    best_lip   = smoothstep(0.02f, 0.14f, d_edge) * (1.0f - smoothstep(0.14f, 0.32f, d_edge))
                               * smoothstep(-0.15f, 0.48f, loc.y);
                    best_crown = smoothstep(0.15f, 0.48f, d_edge) * dome;
                    best_tip   = smoothstep(0.10f, 0.62f, loc.y) * (1.0f - smoothstep(0.05f, 0.36f, d_edge));
                    best_stria = lerp(0.5f, stria_sharp, stria_env);
                    best_keel  = keel_h;
                    best_rnd   = rnd;
                    best_hue   = rnd4;
                } else if (h_mm > second_h) {
                    second_h = h_mm;
                }
            }
        }
    }

    float upstream_shadow = 0.0f;
    if (best_dy > -2) upstream_shadow = max(upstream_shadow, up_shadow_m2);
    if (best_dy > -1) upstream_shadow = max(upstream_shadow, up_shadow_m1);
    if (best_dy > 0)  upstream_shadow = max(upstream_shadow, up_shadow_0);

    SiWinner w;
    float in_scale = (best_dedge > 0.0f) ? 1.0f : 0.0f;
    float skin_base = -3.85f + (macro_warp_val - 0.5f) * 0.40f;
    float under_h = max(second_h, skin_base);
    float edge_blend = smoothstep(0.0f, 0.088f, best_dedge);
    w.height_mm    = (in_scale > 0.5f) ? lerp(under_h, best_h, edge_blend) : skin_base;
    w.d_edge       = best_dedge;
    w.lip_mask     = best_lip * in_scale;
    w.crevice_mask = saturate(max(1.0f - smoothstep(0.0f, 0.022f, best_dedge), upstream_shadow * 0.40f));
    w.under_shadow = saturate(upstream_shadow * 0.94f + (1.0f - in_scale) * 0.90f);
    w.crown_mask   = best_crown * in_scale;
    w.wear_tip     = best_tip * in_scale;
    w.striation    = best_stria;
    w.keel         = best_keel;
    w.cell_rnd     = best_rnd;
    w.cell_hue     = best_hue;
    w.crevice_mask = saturate(w.crevice_mask + seam_contact * 0.06f * (1.0f - best_crown));
    return w;
}

static MaterialEvalOut si_eval_core(float2 uv01, float2 flow_dir, MaterialEcoTraits eco, uint style_id) {
    uint s = eco.seed;
    float wear = saturate(mk_finite_safe(eco.wear, 0.38f));
    float dust = saturate(mk_finite_safe(eco.dust, 0.12f));

    // Flow-aligned basis: when flow_dir == (0, 1), uv_flow == uv01 identically (exact periodicity)
    float f2 = dot(flow_dir, flow_dir);
    float2 fdir = (f2 > 1e-8f) ? (flow_dir * rsqrt(f2)) : float2(0.0f, 1.0f);
    float2 perp = float2(fdir.y, -fdir.x);
    float2 uv_flow = float2(dot(uv01, perp), dot(uv01, fdir));

    // Dense authentic scale packing (rooster tarsus scutes / reptile / fish)
    int2 grid = (style_id == 0u) ? int2(13, 19) : ((style_id == 1u) ? int2(15, 20) : int2(16, 21));

    // Broad anatomical limb/muscle undulation & biological melanin mottling
    float macro_wave  = mk_fbm_tile(uv_flow, int2(2, 2), 3, 0.50f, s + 17u);
    float mid_mottle  = mk_fbm_tile(uv_flow, int2(3, 3), 4, 0.54f, s + 53u);
    float blotch_var  = mk_fbm_tile(uv_flow, int2(6, 6), 3, 0.54f, s + 83u);

    SiWinner sc = si_eval_shingles(uv_flow, grid, s, style_id, macro_wave);

    // Broadband 2048px biological micro-structure (keratin pores, reticulations, flakes & scratches)
    float2 uv_mic       = mk_domain_warp_tile(uv_flow, int2(7, 7), 0.022f, s + 389u);
    float micro_grain   = mk_fbm_tile(uv_mic, int2(64, 64), 4, 0.58f, s + 401u);
    float ultra_grain   = mk_fbm_tile(uv_mic, int2(176, 176), 3, 0.56f, s + 419u);
    float fine_pore     = mk_vnoise_tile(uv_mic, int2(256, 256), s + 443u);
    float keratin_retic = mk_ridged_tile(uv_mic, int2(88, 88), 3, 0.54f, s + 461u);
    // Anisotropic micro-scratches & flaky keratin abrasion on exposed crests/tips
    float scratch_r1    = mk_ridged_tile(uv_mic, int2(52, 18), 3, 0.50f, s + 479u);
    float scratch_r2    = mk_ridged_tile(uv_mic + float2(0.29f, 0.63f), int2(20, 56), 2, 0.48f, s + 521u);
    float scratches     = saturate(smoothstep(0.68f, 0.92f, scratch_r1) * 0.72f
                                 + smoothstep(0.72f, 0.94f, scratch_r2) * 0.52f)
                        * (0.38f + 0.62f * wear) * (1.0f - sc.crevice_mask);
    float flake_noise   = mk_ridged_tile(uv_mic, int2(30, 38), 3, 0.54f, s + 547u);
    float keratin_flake = smoothstep(0.58f, 0.86f, flake_noise) * (sc.lip_mask * 0.82f + sc.wear_tip * 0.52f);
    float skin_wrinkle  = mk_ridged_tile(uv_mic, int2(48, 96), 3, 0.54f, s + 563u);

    // Metric height (mm): anatomical contour + thick shingle overlap + crisp broadband micro-relief
    float h_mm = (macro_wave - 0.5f) * 3.10f
               + (mid_mottle - 0.5f) * 1.15f
               + sc.height_mm
               + (micro_grain - 0.5f) * 0.62f * (1.0f - sc.crevice_mask * 0.45f)
               + (ultra_grain - 0.5f) * 0.28f
               + (keratin_retic - 0.5f) * 0.34f * (1.0f - sc.crevice_mask * 0.5f)
               + keratin_flake * 0.34f
               - scratches * 0.38f
               - sc.crevice_mask * (1.0f - skin_wrinkle) * 0.44f;

    // Style-specific linear RGB palettes (100% dielectric keratin & skin, metallic == 0.0)
    float3 col_skin, col_base, col_crown, col_mottle, col_rim_wear, col_dust;
    if (style_id == 0u) {
        // Style 0: Avian tarsus (rooster/chicken leg) — natural yellow-ochre / amber keratin
        col_skin     = float3(0.028f, 0.022f, 0.017f);
        col_base     = float3(0.205f, 0.115f, 0.025f);
        col_crown    = float3(0.405f, 0.248f, 0.056f);
        col_mottle   = float3(0.125f, 0.068f, 0.019f);
        col_rim_wear = float3(0.525f, 0.385f, 0.185f);
        col_dust     = float3(0.205f, 0.172f, 0.122f);
    } else if (style_id == 1u) {
        // Style 1: Reptile — earthy bronze-olive / amber-umber keeled keratin + charcoal-brown skin
        col_skin     = float3(0.022f, 0.019f, 0.015f);
        col_base     = float3(0.105f, 0.082f, 0.038f);
        col_crown    = float3(0.228f, 0.170f, 0.074f);
        col_mottle   = float3(0.064f, 0.045f, 0.023f);
        col_rim_wear = float3(0.325f, 0.260f, 0.148f);
        col_dust     = float3(0.175f, 0.150f, 0.108f);
    } else {
        // Style 2: Fish — cool slate-olive / silvery-amber cycloid scales + deep blue-grey crevices
        col_skin     = float3(0.020f, 0.026f, 0.030f);
        col_base     = float3(0.128f, 0.162f, 0.152f);
        col_crown    = float3(0.325f, 0.358f, 0.338f);
        col_mottle   = float3(0.072f, 0.095f, 0.090f);
        col_rim_wear = float3(0.455f, 0.478f, 0.465f);
        col_dust     = float3(0.155f, 0.165f, 0.160f);
    }

    // Albedo synthesis: organic per-scale melanin diversity + growth bands + worn keratin rims
    float3 scale_col = lerp(col_base, col_crown, saturate(sc.crown_mask * 0.80f + sc.keel * 0.35f + sc.striation * 0.22f));
    scale_col = lerp(scale_col, col_mottle, smoothstep(0.38f, 0.80f, blotch_var) * 0.54f);
    scale_col *= lerp(0.70f, 1.26f, sc.cell_rnd.x);
    scale_col *= lerp(float3(0.92f, 0.98f, 1.06f), float3(1.10f, 0.99f, 0.88f), sc.cell_hue);
    scale_col *= lerp(0.76f, 1.24f, mid_mottle);
    float tip_abrasion = saturate(sc.wear_tip * (0.45f + 0.55f * wear) + sc.lip_mask * 0.40f + scratches * 0.72f + keratin_flake * 0.62f);
    scale_col = lerp(scale_col, col_rim_wear, tip_abrasion * 0.60f);
    scale_col *= lerp(0.84f, 1.10f, sc.striation);
    scale_col *= lerp(0.82f, 1.18f, micro_grain);
    scale_col *= lerp(0.90f, 1.10f, fine_pore);

    // Blend scale keratin with deep flexible dark skin hinges + overhang shadow
    float3 alb = lerp(scale_col, col_skin, smoothstep(0.38f, 0.90f, sc.crevice_mask));
    alb *= lerp(1.0f, 0.30f, sc.under_shadow * 0.88f);
    alb  = lerp(alb, col_dust, dust * saturate(sc.crevice_mask * 0.75f + sc.under_shadow * 0.45f) * 0.32f);

    // Roughness: waxy/satin keratin on convex crowns [0.36, 0.58] vs matte skin crevices [0.82, 0.94]
    float r_crown_lo = (style_id == 2u) ? 0.26f : 0.36f;
    float r_crown_hi = (style_id == 2u) ? 0.46f : 0.58f;
    float scale_rough = lerp(r_crown_hi, r_crown_lo, saturate(sc.crown_mask * 0.82f + sc.keel * 0.25f));
    scale_rough += tip_abrasion * 0.16f + (micro_grain - 0.5f) * 0.10f + (1.0f - sc.striation) * 0.06f;
    float skin_rough = lerp(0.82f, 0.94f, saturate(1.0f - skin_wrinkle * 0.55f + dust * 0.35f));
    float rough = lerp(scale_rough, skin_rough, smoothstep(0.28f, 0.86f, sc.crevice_mask));

    // Deep Contact AO in skin hinges and tucked under overhanging scale rims
    float ao = saturate(1.0f - sc.crevice_mask * 0.54f - sc.under_shadow * 0.48f - (1.0f - sc.striation) * 0.08f);
    float cavity = saturate(sc.crevice_mask * 0.88f + sc.under_shadow * 0.54f + scratches * 0.26f);

    MaterialEvalOut o = mk_zero_eval_out();
    o.height_mm = h_mm;
    o.albedo    = alb;
    o.roughness = clamp(rough, (style_id == 2u) ? 0.24f : 0.36f, 0.94f);
    o.metallic  = 0.0f;
    o.ao        = clamp(ao, 0.12f, 1.0f);
    o.cavity    = cavity;
    o.porosity  = lerp(0.28f, 0.72f, sc.crevice_mask);
    mk_apply_porosity(o, eco.wetness);
    return mk_clamp_pbr(o);
}

MaterialEvalOut evalScalesImbricated(float2 uv01, MaterialEcoTraits eco) {
    return si_eval_core(uv01, float2(0.0f, 1.0f), eco, 0u);
}

MaterialEvalOut evalScalesImbricated(float2 uv, uint seed) {
    return si_eval_core(uv, float2(0.0f, 1.0f), defaultScalesImbricatedEcoTraits(seed), 0u);
}

MaterialEvalOut evalScalesImbricatedFlow(float2 uv, float2 flow_dir, uint seed, uint style_id) {
    return si_eval_core(uv, flow_dir, defaultScalesImbricatedEcoTraits(seed), style_id);
}
