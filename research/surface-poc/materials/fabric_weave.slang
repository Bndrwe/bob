// =============================================================================
// Bob Express Material: Natural Woven Oatmeal Linen & Charlie Sheen Fuzz
// License: MIT (clean-room implementation, zero external dependencies).
// Targets: Metal MSL/AIR (macOS), Vulkan SPIR-V 1.5, D3D12 HLSL SM 6.0 (Windows).
// =============================================================================
#pragma once
#include "../material_kit.slang"

MaterialEcoTraits defaultFabricWeaveEcoTraits(uint seed) {
    MaterialEcoTraits e = mk_default_eco_traits(seed);
    e.wetness = 0.0f; e.wear = 0.22f; e.moss_cover = 0.0f; e.dust = 0.08f; e.scale_m = 0.90f;
    return e;
}

// Reusable Charlie Sheen BRDF lobe (Estevez & Kulla 2017 microcylinder grazing fuzz)
// for woven fabric, velvet, upholstery, and R3 organic moss surfaces.
float3 fw_charlie_sheen_fuzz(float NdotV, float roughness, float3 tint) {
    float nv    = clamp(mk_finite_safe(NdotV, 0.5f), 0.0f, 1.0f);
    float r     = clamp(mk_finite_safe(roughness, 0.88f), 0.08f, 1.0f);
    float invr  = 1.0f / r;
    float sin_t = sqrt(saturate(1.0f - nv * nv));
    float ndf   = (2.0f + invr) * pow(max(sin_t, 1e-4f), invr) * (1.0f / MK_TAU);
    float vis   = 1.0f / (1.0f + 2.4f * nv);
    return max(mk_finite_safe3(tint, float3(0.0f)), float3(0.0f)) * saturate(ndf * vis);
}

// Periodic 1D spun linen yarn: tight packing, along-yarn slubs/flecks, fibrils & ply twist
static void fw_eval_yarn(
    float u_across, float v_along, int count, uint seed,
    out float profile, out float slub, out float tone, out float fibril, out float fleck, out int idx_out
) {
    float q = frac(u_across) * float(count);
    int idx = mk_wrap_i(int(floor(q)), count);
    float f = q - floor(q) - 0.5f;
    idx_out = idx;

    float r_w   = mk_hash21(int2(idx, 17), seed + 13u);
    float r_t   = mk_hash21(int2(idx, 43), seed + 29u);
    float r_off = mk_hash21(int2(idx, 71), seed + 53u);
    float u_id  = float(idx) / float(count);

    // Along-yarn organic linen slubs (thick spun knots) & crisp dark flax husk flecks
    float slub_n = mk_fbm_tile(float2(u_id, v_along + r_off), int2(count, 12), 3, 0.55f, seed + 89u);
    slub  = smoothstep(0.50f, 0.84f, slub_n);
    fleck = smoothstep(0.80f, 0.93f, mk_vnoise_tile(float2(u_id, v_along + r_off * 0.5f), int2(count, 44), seed + 97u));

    // Hand-loom lateral meander + micro-fiber edge breakup
    float meander = (mk_vnoise_tile(float2(u_id, v_along), int2(count, 10), seed + 113u) - 0.5f) * 0.14f;
    float edge_fz = (mk_vnoise_tile(float2(u_across, v_along), int2(count * 2, count / 2), seed + 149u) - 0.5f) * 0.10f;
    float half_w  = lerp(0.40f, 0.50f, r_w) + slub * 0.10f;
    float d       = abs(f + meander + edge_fz) / max(half_w, 0.22f);

    float arch = sqrt(saturate(1.0f - min(d * d, 1.0f)));
    profile    = arch * (1.0f - smoothstep(0.80f, 1.12f, d));

    // Longitudinal spun flax fibrils + natural 2-ply helical twist ridges
    float str_n = mk_fbm_tile(float2(u_across, v_along), int2(count * 4, count / 2), 2, 0.55f, seed + 173u);
    float ply   = 0.5f + 0.5f * sin((v_along * float(count) * 1.8f + r_off * 6.0f) * MK_TAU + (f + meander) * 11.0f);
    fibril = saturate(str_n * 0.62f + ply * 0.38f);
    tone   = saturate(r_t * 0.58f + slub * 0.42f);
}

MaterialEvalOut evalFabricWeave(float2 uv01, MaterialEcoTraits eco) {
    uint seed = eco.seed;
    // 1. Soft draped cloth folds + multi-scale organic cloth-tension warp (breaks rigid FFT grid!)
    float2 uv_w1   = mk_domain_warp_tile(uv01, int2(2, 2), 0.074f, seed + 7u);
    float2 uv_loom = mk_domain_warp_tile(uv_w1, int2(4, 4), 0.022f, seed + 11u);
    float  warp_n  = mk_fbm_tile(uv01, int2(2, 2), 3, 0.52f, seed + 19u);
    float  fold_1  = sin((uv01.x * 2.0f + uv01.y * 2.0f) * MK_TAU + warp_n * 3.4f);
    float  fold_2  = sin((uv01.x * 3.0f - uv01.y * 2.0f) * MK_TAU + warp_n * 2.6f);
    float  fold_h  = fold_1 * 0.62f + fold_2 * 0.38f;
    float  crease  = mk_fbm_tile(uv_w1, int2(4, 4), 3, 0.50f, seed + 37u) * 2.0f - 1.0f;
    float  macro_fold_mm = fold_h * 3.9f + crease * 1.45f;

    // 2. Interlaced warp & weft oatmeal linen yarns (128 yarns/tile = 16 px/yarn @ 2048px)
    const int kThreads = 128;
    float warp_prof, warp_slub, warp_tone, warp_fib, warp_flk;
    float weft_prof, weft_slub, weft_tone, weft_fib, weft_flk;
    int warp_i, weft_i;
    fw_eval_yarn(uv_loom.x, uv_loom.y, kThreads, seed + 101u, warp_prof, warp_slub, warp_tone, warp_fib, warp_flk, warp_i);
    fw_eval_yarn(uv_loom.y, uv_loom.x, kThreads, seed + 211u, weft_prof, weft_slub, weft_tone, weft_fib, weft_flk, weft_i);

    float parity    = (((warp_i + weft_i) & 1) == 0) ? 1.0f : -1.0f;
    float wx_ph     = (frac(uv_loom.x * float(kThreads)) - 0.5f) * MK_PI;
    float wy_ph     = (frac(uv_loom.y * float(kThreads)) - 0.5f) * MK_PI;
    float warp_arch = 0.5f + 0.5f * parity * cos(wy_ph);
    float weft_arch = 0.5f - 0.5f * parity * cos(wx_ph);

    float h_warp = warp_prof * (0.36f + 0.64f * warp_arch) * (1.0f + warp_slub * 0.32f) + warp_prof * (warp_fib - 0.5f) * 0.24f;
    float h_weft = weft_prof * (0.36f + 0.64f * weft_arch) * (1.0f + weft_slub * 0.32f) + weft_prof * (weft_fib - 0.5f) * 0.24f;

    float warp_dom = smoothstep(-0.06f, 0.06f, h_warp - h_weft);
    float weave_h  = max(h_warp, h_weft);
    float yarn_cov = saturate(max(warp_prof, weft_prof));

    float micro_fuzz = mk_fbm_tile(uv_loom, int2(64, 64), 3, 0.55f, seed + 307u);
    float macro_mott = mk_fbm_tile(uv01, int2(3, 3), 3, 0.52f, seed + 353u);
    float h_mm = macro_fold_mm + (weave_h * 2.15f - 1.20f) + (micro_fuzz - 0.5f) * 0.22f * yarn_cov;

    // 3. Warm natural undyed oatmeal linen / raw ecru-sand palette (linear RGB, R > G > B)
    float3 flax_dark  = float3(0.26f, 0.190f, 0.120f);
    float3 oat_mid    = float3(0.55f, 0.440f, 0.305f);
    float3 ecru_slub  = float3(0.74f, 0.635f, 0.485f);
    float3 fleck_dark = float3(0.18f, 0.125f, 0.075f);
    float3 pore_deep  = float3(0.15f, 0.110f, 0.072f);

    float  sel_tone = lerp(weft_tone, warp_tone, warp_dom);
    float  sel_slub = lerp(weft_slub, warp_slub, warp_dom);
    float  sel_fib  = lerp(weft_fib,  warp_fib,  warp_dom);
    float  sel_flk  = lerp(weft_flk,  warp_flk,  warp_dom);
    float3 yarn_col = lerp(flax_dark, oat_mid, 0.26f + 0.74f * sel_tone);
    yarn_col        = lerp(yarn_col, ecru_slub, saturate(sel_slub * 0.58f + (sel_fib - 0.5f) * 0.26f));
    yarn_col        = lerp(yarn_col, fleck_dark, sel_flk * 0.58f);
    yarn_col       *= lerp(0.90f, 1.08f, warp_dom) * lerp(0.84f, 1.14f, macro_mott);

    float crown_nv   = saturate(1.0f - weave_h * 0.58f);
    float3 fuzz_lift = fw_charlie_sheen_fuzz(crown_nv, 0.88f, float3(0.15f, 0.13f, 0.095f)) * (0.45f + 0.55f * micro_fuzz);
    float3 alb       = lerp(pore_deep, yarn_col + fuzz_lift, smoothstep(0.05f, 0.36f, yarn_cov));
    alb              = lerp(alb, float3(0.58f, 0.49f, 0.37f), saturate(eco.wear * 0.18f + eco.dust * 0.14f));

    // 4. Matte textile PBR (roughness strictly [0.82, 0.96], metallic = 0.0)
    float fold_ao = 0.52f + 0.48f * saturate(fold_h * 0.5f + 0.5f);
    float cavity  = saturate(1.0f - smoothstep(0.12f, 0.76f, weave_h));
    float ao      = saturate(fold_ao * (0.44f + 0.56f * smoothstep(0.05f, 0.70f, weave_h) - (1.0f - yarn_cov) * 0.22f));
    float rough   = lerp(0.84f, 0.95f, saturate(0.35f + 0.35f * micro_fuzz + 0.30f * cavity - eco.wear * 0.08f));

    MaterialEvalOut o = mk_zero_eval_out();
    o.height_mm = h_mm;
    o.albedo    = alb;
    o.roughness = clamp(rough, 0.82f, 0.96f);
    o.metallic  = 0.0f;
    o.ao        = ao;
    o.cavity    = cavity;
    o.porosity  = 0.88f;
    mk_apply_porosity(o, eco.wetness);
    if (eco.wetness <= 1e-4f) o.roughness = clamp(o.roughness, 0.82f, 0.96f);
    return mk_clamp_pbr(o);
}
