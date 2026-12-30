// Thin Slang module bridge isolating material_kit.slang-based F_v3/MatPipe headers
// (moss_groundcover.slang, alpine_snow.slang, deform_stamp.slang) from forest_floor MaterialEcoTraits.
module moss_r3_bridge;

import biome_recipe;

#define MAT_PIPE_NO_STANDALONE_ENTRY
#include "../materials/moss_groundcover.slang"
#include "../materials/alpine_snow.slang"
#include "../mat_pipe/deform_stamp.slang"

public struct AlpineSnowSample {
    public float3 albedo;
    public float  roughness;
    public float  height_mm;
    public float  ao;
    public float3 grad_xz;
};

public AlpineSnowSample bridge_eval_alpine_snow(float2 uv01, uint seed) {
    MaterialEcoTraits eco = mk_default_eco_traits(seed);
    eco.wetness = 0.05f; eco.wear = 0.12f; eco.dust = 0.08f;
    MaterialEvalOut sn = evalAlpineSnow(uv01, eco);
    float sx = evalAlpineSnow(uv01 + float2(0.008f, 0.0f), eco).height_mm - sn.height_mm;
    float sz = evalAlpineSnow(uv01 + float2(0.0f, 0.008f), eco).height_mm - sn.height_mm;
    AlpineSnowSample o = { sn.albedo, sn.roughness, sn.height_mm, sn.ao, float3(sx, 0.0f, sz) * 0.12f };
    return o;
}

static DeformParams bridge_make_deform_params(float snow_f, float plasticity, float wetness, uint seed) {
    DeformParams dp = ds_default_params(seed ^ 0xD3F0u);
    dp.regime              = (snow_f > 0.5f) ? DS_REGIME_GRANULAR : DS_REGIME_COHESIVE;
    dp.yield_stress_kpa    = lerp(12.0f, 6.5f, snow_f);
    dp.stiffness_kpa       = lerp(48.0f, 28.0f, snow_f);
    dp.plasticity          = saturate(plasticity);
    dp.recovery_rate       = lerp(0.18f, 0.06f, snow_f);
    dp.max_indent_mm       = lerp(32.0f, 52.0f, snow_f);
    dp.rim_volume_ratio    = 0.45f;
    dp.compact_darken      = lerp(0.50f, 0.58f, snow_f);
    dp.angle_of_repose_deg = lerp(70.0f, 40.0f, snow_f);
    dp.wetness             = saturate(wetness);
    dp.porosity            = lerp(0.68f, 0.62f, snow_f);
    return dp;
}

static void bridge_eval_stamps_at(
    inout MaterialEvalOut m, float3 world_pos, DeformParams dp,
    StructuredBuffer<BiomeContactStamp> stamps, uint stamp_count, float tile_m
) {
    float inv_tile = 1.0f / max(tile_m, 0.1f);
    float2 uv01 = frac(world_pos.xz * inv_tile);
    uint n = min(stamp_count, 32u);
    for (uint i = 0u; i < n; ++i) {
        BiomeContactStamp st = stamps[i];
        if (st.sole_type == SOLE_NONE || st.mass_kg <= 1e-3f) continue;
        float2 d_m = world_pos.xz - st.world_pos.xz;
        if (dot(d_m, d_m) > 0.30f) continue;
        ContactLoad load = { st.mass_kg, st.contact_area_cm2, st.impact_factor, st.sole_type };
        ds_apply_footprint_aged(m, uv01, dp, load, frac(st.world_pos.xz * inv_tile), st.heading, 1.0f, st.age_s);
    }
}

public void bridge_apply_contact_stamps(
    inout float3 alb, inout float rgh, inout float ao, inout float3 n_world, out float out_h_deform_m,
    float cavity, float3 world_pos, float snow_f, float plasticity, float wetness, uint seed,
    StructuredBuffer<BiomeContactStamp> stamps, uint stamp_count, float tile_m
) {
    out_h_deform_m = 0.0f;
    if (stamp_count == 0u || plasticity <= 1e-4f) return;
    DeformParams dp = bridge_make_deform_params(snow_f, plasticity, wetness, seed);
    MaterialEvalOut mo = mk_zero_eval_out();
    mo.albedo = alb; mo.roughness = rgh; mo.height_mm = 0.0f; mo.ao = ao; mo.cavity = cavity; mo.porosity = dp.porosity;
    bridge_eval_stamps_at(mo, world_pos, dp, stamps, stamp_count, tile_m);
    if (abs(mo.height_mm) > 0.05f) {
        MaterialEvalOut mx = mk_zero_eval_out(); mx.albedo = alb; mx.roughness = rgh; mx.ao = ao; mx.porosity = dp.porosity;
        MaterialEvalOut mz = mk_zero_eval_out(); mz.albedo = alb; mz.roughness = rgh; mz.ao = ao; mz.porosity = dp.porosity;
        bridge_eval_stamps_at(mx, world_pos + float3(0.012f, 0.0f, 0.0f), dp, stamps, stamp_count, tile_m);
        bridge_eval_stamps_at(mz, world_pos + float3(0.0f, 0.0f, 0.012f), dp, stamps, stamp_count, tile_m);
        float3 d_grad = float3((mx.height_mm - mo.height_mm) / 12.0f, 0.0f, (mz.height_mm - mo.height_mm) / 12.0f);
        alb = mo.albedo; rgh = mo.roughness; ao = mo.ao;
        out_h_deform_m = mo.height_mm * 0.001f;
        n_world = normalize(n_world - d_grad * 1.45f);
    }
}
