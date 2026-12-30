// =============================================================================
// Bob Express Material: Soft Directional Bird Down Plumage (AAA Imbricated Relief)
// License: MIT (clean-room implementation, zero external dependencies).
// Targets: Metal MSL/AIR (macOS), Vulkan SPIR-V 1.5, D3D12 HLSL SM 6.0 (Windows).
//
// Exports:
//   - defaultDownPlumageEcoTraits(uint seed = 42u)
//   - dp_charlie_sheen_fuzz(float NdotV, float roughness, float3 tint)
//   - evalDownPlumageFlow(float2 uv, float2 flow_dir, uint seed, float fluff_density)
//   - evalDownPlumage(float2 uv, uint seed)
//   - evalDownPlumage(float2 uv, MaterialEcoTraits eco)
// =============================================================================
#pragma once
#include "../material_kit.slang"

MaterialEcoTraits defaultDownPlumageEcoTraits(uint seed = 42u) {
    MaterialEcoTraits e = mk_default_eco_traits(seed);
    e.wetness    = 0.0f;
    e.wear       = 0.15f;
    e.moss_cover = 0.0f;
    e.dust       = 0.04f;
    e.scale_m    = 0.90f;
    return e;
}

// Reusable Charlie Sheen BRDF lobe (Estevez & Kulla 2017 microcylinder grazing fuzz)
// Produces the soft velvety grazing halo on silky bird down plumage and micro-barbs.
float3 dp_charlie_sheen_fuzz(float NdotV, float roughness, float3 tint) {
    float nv    = clamp(mk_finite_safe(NdotV, 0.5f), 0.0f, 1.0f);
    float r     = clamp(mk_finite_safe(roughness, 0.80f), 0.08f, 1.0f);
    float invr  = 1.0f / r;
    float sin_t = sqrt(saturate(1.0f - nv * nv));
    float ndf   = (2.0f + invr) * pow(max(sin_t, 1e-4f), invr) * (1.0f / MK_TAU);
    float vis   = 1.0f / (1.0f + 2.2f * nv);
    return max(mk_finite_safe3(tint, float3(0.0f)), float3(0.0f)) * saturate(ndf * vis);
}

struct DpTuftLayerOut {
    float height;      // [0, 1] overlapping plume elevation
    float tip_mask;    // [0, 1] root-to-tip longitudinal parameter (0=root, 1=silky tip)
    float barb_signal; // [0, 1] soft splayed chevron barbule & silky filament signal
    float tone;        // [0, 1] per-tuft natural pheomelanin color variation
    float root_ao;     // [0, 1] soft underlap occlusion (0=deep root pocket, 1=exposed crown)
    float coverage;    // [0, 1] soft plume density mask
};

// Evaluates one organic layer of overlapping directional soft down tufts.
// Uses dy in [-2, 1] with exact periodic wrap (ZERO cell-boundary clipping seams!),
// smooth-max imbrication (ZERO hard Voronoi cracks), and chirped splayed barbules.
static DpTuftLayerOut dp_eval_tuft_layer(
    float2 uv_flow, int2 period, float tuft_len, float tuft_wid, float splay_rad,
    float barb_freq, float phase_jitter, float silky_bed, uint seed
) {
    int2 per = max(period, int2(2, 2));
    float2 fper = float2(per);
    float2 q = frac(uv_flow) * fper;
    int2 base = clamp(int2(floor(q)), int2(0, 0), per - int2(1, 1));
    float2 f = q - float2(base);

    float w_sum    = 0.0f;
    float h_sum    = 0.0f;
    float tip_sum  = 0.0f;
    float barb_sum = 0.0f;
    float tone_sum = 0.0f;
    float cov_acc  = 0.0f;
    float max_h    = 0.0f;

    // dy in [-2, 1], dx in [-1, 1] guarantees long overlapping plumes never clip at cell edges
    for (int dy = -2; dy <= 1; ++dy) {
        for (int dx = -1; dx <= 1; ++dx) {
            int2 cell = mk_wrap_i2(base + int2(dx, dy), per);

            float2 rnd  = mk_hash22(cell, seed + 17u);
            float  r_a  = mk_hash21(cell, seed + 53u);
            float  r_l  = mk_hash21(cell, seed + 89u);
            float  r_t  = mk_hash21(cell, seed + 131u);
            float  r_b  = mk_hash21(cell, seed + 197u);

            // Irregular staggered root placement breaks lattice periodicity completely
            float stagger = ((cell.y & 1) != 0) ? 0.5f : 0.0f;
            float2 root_pt = float2(float(dx) + stagger, float(dy))
                           + lerp(float2(0.06f, 0.10f), float2(0.94f, 0.88f), rnd);

            float2 diff = f - root_pt;
            // Natural sweeping fan splay angle breaks strict vertical alignment
            float ang = (r_a - 0.5f) * 2.0f * splay_rad;
            float2 loc = mk_rot2(diff, ang);

            // Keep max len_i <= 1.52 so plumes strictly vanish before dy = -3
            float len_i = min(tuft_len * lerp(0.74f, 1.24f, r_l), 1.52f);
            float wid_i = min(tuft_wid * lerp(0.80f, 1.20f, r_b), 0.96f);

            float t = loc.y / max(len_i, 0.15f);
            if (t < -0.10f || t > 1.08f) continue;

            // Gentle sweeping curvature along plume spine
            float curve = (r_b - 0.5f) * 0.44f * wid_i;
            float lx = loc.x - curve * t * t;

            // Full plush down-plume envelope with finely feathered tapered tips
            float w_env  = sin(saturate(t) * MK_PI);
            float w_prof = wid_i * (0.30f + 0.70f * pow(max(w_env, 1e-4f), 0.52f));
            float side   = abs(lx) / max(w_prof, 0.05f);
            if (side > 1.24f) continue;

            // Frequency-chirped splayed chevron barbules (soft gossamer ridges, no black grooves)
            float bf_i = barb_freq * lerp(0.68f, 1.42f, r_a) * (1.0f + 0.25f * side);
            float b_coord = abs(lx) * bf_i - t * (bf_i * 0.44f) + phase_jitter * 2.2f + r_t * 9.7f;
            float b1 = 0.5f + 0.5f * sin(b_coord * MK_TAU);
            float b2 = 0.5f + 0.5f * sin((b_coord * 1.73f + r_b * 6.3f) * MK_TAU);
            float barb_raw = saturate(b1 * 0.58f + b2 * 0.42f);
            float barb_sig = saturate(lerp(0.22f, 1.0f, barb_raw) * 0.62f + silky_bed * 0.38f);

            // Feathered wispy edges so plumes dissolve seamlessly into fine silky hairs
            float fray = (barb_raw - 0.5f) * lerp(0.26f, 0.68f, saturate(t));
            float lat_mask  = 1.0f - smoothstep(0.38f, 1.12f, side + fray * 0.52f);
            float root_mask = smoothstep(-0.08f, 0.22f, t);
            float tip_mask  = 1.0f - smoothstep(0.58f + fray * 0.28f, 1.05f, t);
            float cov = saturate(lat_mask * root_mask * tip_mask);
            if (cov <= 1e-4f) continue;

            // Soft plush convex loft + delicate rachis fullness + silky micro-barb ridges
            float arch = sqrt(saturate(1.0f - min(side * side * 0.78f, 1.0f)));
            float rachis = exp2(-side * side * 18.0f) * (1.0f - smoothstep(0.42f, 0.88f, t)) * 0.12f;
            float lift = smoothstep(0.0f, 0.52f, t) * (1.0f - 0.26f * smoothstep(0.70f, 1.04f, t));
            float local_h = cov * saturate(0.24f + 0.46f * lift + 0.20f * arch + rachis + (barb_sig - 0.5f) * 0.20f);

            // Smooth-max imbrication weight: lush overlapping down without hard seams
            float order_z = -float(dy) * 0.32f + local_h * 0.85f + (r_l - 0.5f) * 0.24f;
            float w = cov * exp2(clamp(order_z * 5.2f, -10.0f, 10.0f));

            w_sum    += w;
            h_sum    += w * local_h;
            tip_sum  += w * saturate(t);
            barb_sum += w * barb_sig;
            tone_sum += w * saturate(r_t * 0.68f + r_a * 0.32f);
            cov_acc  += cov;
            max_h     = max(max_h, local_h);
        }
    }

    float inv_w = (w_sum > 1e-5f) ? rcp(w_sum) : 0.0f;
    DpTuftLayerOut o;
    o.height      = (w_sum > 1e-5f) ? saturate(lerp(h_sum * inv_w, max_h, 0.35f)) : (0.14f + 0.12f * silky_bed);
    o.tip_mask    = (w_sum > 1e-5f) ? saturate(tip_sum * inv_w) : 0.12f;
    o.barb_signal = (w_sum > 1e-5f) ? saturate(barb_sum * inv_w) : silky_bed;
    o.tone        = (w_sum > 1e-5f) ? saturate(tone_sum * inv_w) : 0.45f;
    o.coverage    = saturate(1.0f - exp2(-cov_acc * 1.45f));
    // Soft plush root AO: deep warm shadow at tucked roots, bright on sunlit outer tips
    o.root_ao     = saturate(lerp(0.24f, 1.0f, smoothstep(0.05f, 0.70f, o.tip_mask)) * (0.38f + 0.62f * o.height));
    return o;
}

// Core directional down plumage evaluator with explicit flow direction & fluff density.
MaterialEvalOut evalDownPlumageFlow(float2 uv, float2 flow_dir, uint seed, float fluff_density) {
    float density = clamp(mk_finite_safe(fluff_density, 1.0f), 0.25f, 2.0f);

    // Orthonormal flow frame (v_along = flow_dir, u_across = perpendicular).
    // When flow_dir == (0, 1), uv_flow == uv exactly for bit-exact tile periodicity.
    float2 fd = mk_finite_safe3(float3(flow_dir, 0.0f), float3(0.0f, 1.0f, 0.0f)).xy;
    float fd_len = length(fd);
    float2 dir  = (fd_len > 1e-5f) ? (fd / fd_len) : float2(0.0f, 1.0f);
    float2 perp = float2(dir.y, -dir.x);
    float2 uv_flow = float2(dot(uv, perp), dot(uv, dir));

    // 1. Sweeping multi-scale organic flow currents (natural curved plumage flow)
    float2 flow_w1 = mk_domain_warp_tile(uv_flow, int2(2, 2), 0.115f, seed + 11u);
    float2 flow_w2 = mk_domain_warp_tile(flow_w1, int2(5, 3), 0.036f, seed + 29u);
    float  macro_loft = mk_fbm_tile(flow_w1, int2(3, 2), 3, 0.54f, seed + 41u);
    float  macro_mott = mk_fbm_tile(flow_w1, int2(3, 3), 3, 0.55f, seed + 67u);
    float  phase_jit  = mk_fbm_tile(flow_w2, int2(7, 5), 3, 0.55f, seed + 79u);

    // 2. Continuous 2048px silky underdown micro-filament bed (eliminates bald gaps!)
    float2 uv_fil  = mk_domain_warp_tile(flow_w2, int2(13, 7), 0.014f, seed + 389u);
    float fil_mid  = mk_ridged_tile(uv_fil, int2(127, 29), 2, 0.55f, seed + 401u);
    float fil_fine = mk_vnoise_tile(uv_fil, int2(281, 59), seed + 467u);
    float fil_ultr = mk_vnoise_tile(uv_fil + float2(0.17f, 0.31f), int2(487, 97), seed + 521u);
    float silky_bed = saturate(fil_mid * 0.42f + fil_fine * 0.36f + fil_ultr * 0.22f);

    // 3. Three dense overlapping imbricated scales of soft directional down plumes
    DpTuftLayerOut L0 = dp_eval_tuft_layer(
        flow_w1, int2(11, 7), 1.38f, 0.88f, 0.46f, 8.0f, phase_jit, silky_bed, seed + 101u
    );
    DpTuftLayerOut L1 = dp_eval_tuft_layer(
        flow_w2 + float2(0.23f, 0.41f), int2(19, 11), 1.42f, 0.84f, 0.42f, 10.5f, phase_jit, silky_bed, seed + 211u
    );
    DpTuftLayerOut L2 = dp_eval_tuft_layer(
        flow_w2 + float2(0.57f, 0.19f), int2(31, 17), 1.36f, 0.80f, 0.48f, 12.5f, phase_jit, silky_bed, seed + 307u
    );

    // Smooth hierarchical overlap blending over continuous silky underdown bed
    float w1 = smoothstep(0.10f, 0.72f, L1.height * 0.86f + L1.coverage * 0.24f);
    float w2 = smoothstep(0.14f, 0.78f, L2.height * 0.84f + L2.coverage * 0.22f) * saturate(0.48f + 0.44f * density);

    float h_tufts  = lerp(L0.height * 0.72f, L1.height, w1);
    h_tufts        = lerp(h_tufts, max(h_tufts * 0.84f, L2.height * 1.06f), w2 * 0.76f);
    float tip_eff  = lerp(lerp(L0.tip_mask, L1.tip_mask, w1), L2.tip_mask, w2 * 0.72f);
    float barb_eff = lerp(lerp(L0.barb_signal, L1.barb_signal, w1), L2.barb_signal, w2 * 0.68f);
    float tone_eff = lerp(lerp(L0.tone, L1.tone, w1), L2.tone, w2 * 0.55f);

    float micro_strand = saturate(barb_eff * 0.58f + silky_bed * 0.42f);

    // 4. Metric height relief (mm): plush billowing loft + layered tufts + delicate silky filaments
    float fluff_amp = lerp(0.75f, 1.25f, saturate((density - 0.25f) / 1.75f));
    float h_mm = (macro_loft - 0.5f) * 3.0f
               + (h_tufts - 0.48f) * 6.2f * fluff_amp
               + (micro_strand - 0.5f) * 1.45f * (0.42f + 0.58f * h_tufts);

    // 5. Soft Root AO (deep warm pockets under overlapping tufts, bright sunlit tips)
    float ao_base = lerp(L0.root_ao, L1.root_ao, w1 * 0.78f);
    ao_base       = lerp(ao_base, L2.root_ao, w2 * 0.58f);
    float root_ao = saturate(0.20f + 0.80f * (ao_base * (0.74f + 0.26f * macro_loft) * (0.78f + 0.22f * micro_strand)));
    float cavity  = saturate(1.0f - smoothstep(0.14f, 0.84f, h_tufts * 0.72f + tip_eff * 0.28f));

    // 6. Rich warm natural bird down palette (deep chestnut roots -> copper-amber -> sunlit honey-gold tips)
    float3 col_root   = float3(0.036f, 0.010f, 0.003f); // deep warm dark-chestnut underdown root
    float3 col_russet = float3(0.205f, 0.056f, 0.011f); // rich mahogany-russet body
    float3 col_amber  = float3(0.495f, 0.188f, 0.032f); // warm glowing copper-amber mid-plume
    float3 col_gold   = float3(0.815f, 0.445f, 0.098f); // luminous sunlit golden-honey barb tips

    float grad_t = saturate(tip_eff * 0.56f + h_tufts * 0.44f);
    float3 plum_col = lerp(col_root, col_russet, smoothstep(0.04f, 0.40f, grad_t));
    plum_col = lerp(plum_col, col_amber, smoothstep(0.28f, 0.72f, grad_t));
    plum_col = lerp(plum_col, col_gold, smoothstep(0.56f, 0.96f, grad_t) * (0.45f + 0.55f * micro_strand));

    // Natural per-tuft pheomelanin variation + macro mottling + silky filament luminosity
    float3 var_tint = lerp(float3(0.76f, 0.68f, 0.62f), float3(1.22f, 1.12f, 0.94f), tone_eff);
    plum_col *= var_tint * lerp(0.80f, 1.20f, macro_mott) * lerp(0.78f, 1.24f, micro_strand);

    // Gentle velvety Charlie Sheen grazing halo on exposed sunlit silky tips
    float crown_nv = saturate(1.0f - (h_tufts * 0.52f + tip_eff * 0.30f));
    float3 sheen_halo = dp_charlie_sheen_fuzz(crown_nv, 0.78f, float3(0.16f, 0.10f, 0.036f))
                      * (0.32f + 0.68f * micro_strand) * smoothstep(0.28f, 0.86f, grad_t);
    float3 alb = plum_col + sheen_halo;

    // 7. Silky-matte plumage PBR: roughness strictly [0.72, 0.90] when dry, metallic == 0.0
    float rough = lerp(0.89f, 0.73f, saturate(tip_eff * 0.48f + micro_strand * 0.37f + h_tufts * 0.15f));
    rough = clamp(rough + (1.0f - root_ao) * 0.04f, 0.72f, 0.90f);

    MaterialEvalOut o = mk_zero_eval_out();
    o.height_mm = h_mm;
    o.albedo    = alb;
    o.roughness = rough;
    o.metallic  = 0.0f;
    o.ao        = root_ao;
    o.cavity    = cavity;
    o.porosity  = 0.78f;
    return mk_clamp_pbr(o);
}

MaterialEvalOut evalDownPlumage(float2 uv, MaterialEcoTraits eco) {
    float density = clamp(1.0f - eco.wear * 0.25f, 0.65f, 1.35f);
    MaterialEvalOut o = evalDownPlumageFlow(uv, float2(0.0f, 1.0f), eco.seed, density);
    if (eco.dust > 1e-4f) {
        o.albedo = lerp(o.albedo, float3(0.42f, 0.32f, 0.20f), saturate(eco.dust * 0.12f) * o.ao);
    }
    mk_apply_porosity(o, eco.wetness);
    if (eco.wetness <= 1e-4f) {
        o.roughness = clamp(o.roughness, 0.72f, 0.90f);
    }
    return mk_clamp_pbr(o);
}

MaterialEvalOut evalDownPlumage(float2 uv, uint seed) {
    return evalDownPlumage(uv, defaultDownPlumageEcoTraits(seed));
}
