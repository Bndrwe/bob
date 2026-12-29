// =============================================================================
// Bob Express Material: Matte Satin Porcelain / Natural Ceramic Floor Tiles
// Target: HomeARC & Aethera interiors (rooms, kitchens, architectural floors).
// License: MIT (100% clean-room implementation, zero external assets).
// =============================================================================
#include "../material_kit.slang"

MaterialEcoTraits defaultTileCeramicEcoTraits(uint seed) {
    MaterialEcoTraits e = mk_default_eco_traits(seed);
    e.wetness    = 0.0f;
    e.wear       = 0.20f;
    e.moss_cover = 0.0f;
    e.dust       = 0.14f;
    e.scale_m    = 0.90f;
    return e;
}

static float tc_sd_rounded_box(float2 p, float2 half_ext, float radius) {
    float2 q = abs(p) - half_ext + float2(radius, radius);
    return length(max(q, float2(0.0f, 0.0f))) + min(max(q.x, q.y), 0.0f) - radius;
}

MaterialEvalOut evalTileCeramic(float2 uv01, MaterialEcoTraits eco) {
    float tile_span_m = max(eco.scale_m, 0.20f);
    // 3x4 architectural satin porcelain tiles (30cm x 22.5cm at 0.90m)
    // Half-row stagger on even row count (4) guarantees exact [0, 1)^2 periodicity.
    const int2 grid = int2(3, 4);
    float2 uv = frac(uv01);
    float row_f = uv.y * float(grid.y);
    int row = int(floor(row_f));
    float stagger = ((row & 1) != 0) ? 0.5f : 0.0f;
    float col_f = uv.x * float(grid.x) + stagger;
    int col = int(floor(col_f));

    int2 cell = mk_wrap_i2(int2(col, row), grid);
    float2 local01 = float2(frac(col_f), frac(row_f));
    float2 cell_mm = (tile_span_m * 1000.0f) / float2(float(grid.x), float(grid.y));
    float2 p_mm = (local01 - 0.5f) * cell_mm;

    // Deterministic per-tile IDs for natural V2-V3 tonal variation, orientation & lippage
    float2 rnd_a = mk_hash22(cell, eco.seed + 17u);
    float2 rnd_b = mk_hash22(cell, eco.seed + 73u);
    float  rnd_c = mk_hash21(cell, eco.seed + 149u);

    // Crisp 3.8 mm recessed cement grout joint + 2.4 mm micro-beveled edge
    float joint_half_mm = 1.90f;
    float bevel_mm      = 2.40f;
    float corner_r_mm   = 1.50f;
    float2 half_ext_mm  = 0.5f * cell_mm - float2(joint_half_mm, joint_half_mm);

    float edge_jitter = (mk_fbm_tile(uv, int2(40, 40), 3, 0.50f, eco.seed + 211u) - 0.5f) * 0.34f;
    float sdf_mm = tc_sd_rounded_box(p_mm, half_ext_mm, corner_r_mm) + edge_jitter;

    float grout_mask = smoothstep(-0.26f, 0.34f, sdf_mm);
    float tile_mask  = 1.0f - grout_mask;
    float bevel_t    = saturate((-sdf_mm) / bevel_mm);
    float bevel_prof = smoothstep(0.0f, 1.0f, bevel_t);
    float bevel_band = smoothstep(0.0f, 0.42f, bevel_t) * (1.0f - smoothstep(0.58f, 1.0f, bevel_t));

    // Per-tile decoupled rotated mineral coordinates (organic stone, zero dots/grid)
    float grain_ang = (rnd_b.x - 0.5f) * 0.55f + floor(rnd_b.y * 4.0f) * (MK_PI * 0.5f);
    float2 rot_uv = frac(mk_rot2(local01 - 0.5f, grain_ang) * 0.84f + rnd_a * 0.93f);
    float2 warp1  = mk_domain_warp_tile(rot_uv, int2(2, 2), 0.11f, eco.seed + 307u);
    float2 warp2  = mk_domain_warp_tile(warp1, int2(5, 5), 0.042f, eco.seed + 349u);

    // Multi-scale honed limestone/porcelain: flowing strata, delicate veins & fine silt grain
    float strata_wave = 0.5f + 0.5f * sin(warp2.y * MK_TAU * 3.0f + warp1.x * 4.8f + rnd_c * MK_TAU);
    float cloud_macro = mk_fbm_tile(warp1, int2(3, 3), 5, 0.54f, eco.seed + 353u);
    float cloud_mid   = mk_fbm_tile(warp2, int2(8, 8), 5, 0.55f, eco.seed + 389u);
    float vein_light  = smoothstep(0.68f, 0.93f, mk_ridged_tile(warp2, int2(4, 5), 5, 0.50f, eco.seed + 409u));
    float vein_dark   = smoothstep(0.75f, 0.95f, mk_ridged_tile(frac(warp2 + float2(0.31f, 0.47f)), int2(5, 6), 5, 0.48f, eco.seed + 443u));
    float fine_silt   = mk_fbm_tile(rot_uv, int2(36, 36), 5, 0.58f, eco.seed + 467u);
    float ultra_grain = mk_fbm_tile(rot_uv, int2(96, 96), 3, 0.55f, eco.seed + 499u);

    // Almost imperceptible kiln-fired satin glaze micro-undulation + subtle lippage
    float glaze_wave = (cloud_macro - 0.5f) * 0.20f
                     + (cloud_mid - 0.5f) * 0.12f
                     + (fine_silt - 0.5f) * 0.07f
                     + (ultra_grain - 0.5f) * 0.03f
                     - vein_dark * 0.10f;
    float2 tilt = (rnd_b - 0.5f) * 0.0013f;
    float lippage_mm = (rnd_c - 0.5f) * 0.24f + dot(tilt, p_mm);
    float h_tile_mm = lippage_mm + glaze_wave - (1.0f - bevel_prof) * 1.48f;

    // Recessed matte cementitious grout (-2.5 mm nominal, concave meniscus + coarse mineral sand)
    float grout_center = saturate(sdf_mm / max(joint_half_mm, 0.5f));
    float grout_sand   = (mk_fbm_tile(uv, int2(96, 96), 4, 0.58f, eco.seed + 631u) - 0.5f) * 0.72f;
    float grout_micro  = (mk_fbm_tile(uv, int2(220, 220), 3, 0.56f, eco.seed + 683u) - 0.5f) * 0.34f;
    float h_grout_mm   = -2.38f - 0.40f * smoothstep(0.0f, 1.0f, grout_center) + grout_sand + grout_micro;
    float h_mm = lerp(h_tile_mm, h_grout_mm, grout_mask);

    // Natural honed warm limestone / architectural stone porcelain palette (linear RGB)
    float3 stone_ivory = float3(0.555f, 0.488f, 0.398f);
    float3 stone_warm  = float3(0.388f, 0.338f, 0.275f);
    float3 stone_umbra = float3(0.242f, 0.210f, 0.172f);
    float3 calcite_col = float3(0.665f, 0.610f, 0.520f);
    float3 mineral_dk  = float3(0.160f, 0.138f, 0.114f);

    float strata_mix = saturate(cloud_macro * 0.52f + strata_wave * 0.28f + cloud_mid * 0.20f);
    float3 tile_alb = lerp(stone_warm, stone_ivory, smoothstep(0.20f, 0.82f, strata_mix));
    tile_alb = lerp(tile_alb, stone_umbra, smoothstep(0.54f, 0.88f, cloud_mid) * 0.38f);
    tile_alb = lerp(tile_alb, calcite_col, vein_light * 0.40f);
    tile_alb = lerp(tile_alb, mineral_dk, vein_dark * 0.36f);
    tile_alb *= lerp(0.92f, 1.08f, saturate(fine_silt * 0.68f + ultra_grain * 0.32f));
    // Natural kiln-batch per-tile tonal & warmth variation
    float3 batch_tint = lerp(float3(0.89f, 0.91f, 0.94f), float3(1.09f, 1.05f, 0.98f), rnd_a.x);
    tile_alb *= batch_tint * lerp(0.88f, 1.11f, rnd_a.y);
    tile_alb = lerp(tile_alb, tile_alb * 1.07f, bevel_band * 0.45f);

    // Deep matte mineral cement grout with fine quartz sand texture
    float grout_var  = mk_fbm_tile(uv, int2(24, 24), 3, 0.54f, eco.seed + 739u);
    float3 grout_alb = lerp(float3(0.072f, 0.068f, 0.062f), float3(0.132f, 0.124f, 0.112f), grout_var);
    grout_alb = lerp(grout_alb, float3(0.220f, 0.206f, 0.184f), smoothstep(0.58f, 0.85f, grout_micro + 0.5f) * 0.40f);
    grout_alb *= lerp(0.82f, 1.12f, saturate(grout_sand * 0.85f + 0.5f));

    // Subtle mineral dust in recessed grout and micro-bevel edges
    float3 dust_col = float3(0.28f, 0.255f, 0.222f);
    float dust_w = saturate(eco.dust) * (0.04f * tile_mask + 0.20f * bevel_band + 0.28f * grout_mask);
    float3 albedo = lerp(lerp(tile_alb, grout_alb, grout_mask), dust_col, dust_w);

    // Roughness: satin glazed porcelain [0.22, 0.38] vs completely matte cement grout [0.86, 0.95]
    float r_tile = lerp(0.24f, 0.365f, saturate(cloud_mid * 0.40f + fine_silt * 0.34f + vein_dark * 0.26f - vein_light * 0.18f));
    r_tile += (rnd_c - 0.5f) * 0.030f + bevel_band * 0.030f - saturate(eco.wear) * 0.030f + saturate(eco.dust) * 0.025f;
    r_tile = clamp(r_tile, 0.22f, 0.38f);
    float r_grout = clamp(lerp(0.875f, 0.948f, saturate(grout_var * 0.55f + (grout_sand + 0.35f) * 0.50f)), 0.86f, 0.95f);
    float roughness = lerp(r_tile, r_grout, grout_mask);

    MaterialEvalOut o = mk_zero_eval_out();
    o.height_mm = h_mm;
    o.albedo    = albedo;
    o.roughness = roughness;
    o.metallic  = 0.0f;
    o.cavity    = saturate(grout_mask * 0.95f + bevel_band * 0.24f + vein_dark * 0.14f * tile_mask);
    o.ao        = saturate(1.0f - grout_mask * (0.45f + 0.18f * (1.0f - grout_center)) - bevel_band * 0.12f);
    o.porosity  = lerp(0.08f, 0.84f, grout_mask);
    mk_apply_porosity(o, eco.wetness);
    return mk_clamp_pbr(o);
}
