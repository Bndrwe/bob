// Bob Procedural Biome Generation — Layer 1 (R3): Biome Field & Dual-Cascade Surface Clipmap
// Pilot Biome #1: Medieval Forest Trail (Chiseled Flagstones + Humus/Gravel + Olive Moss R3 + Leaf Litter)
// Reuses F_v3 materials, surface_blend, surface_wetness, surface_lod directly (0 duplication).
// Targets: Metal MSL (macOS), Vulkan SPIR-V, D3D12 HLSL SM 6.0 (Windows). MIT/Apache-2.0.

module biome_field;

import surface_blend;
import surface_wetness;
import surface_lod;
import cobblestone_flagstone;
import dirt_gravel;
import forest_floor_leaf_litter;
import moss_r3_bridge;

public namespace biome {
public struct MaterialEcoTraits {
    public float soil_fertility, crevice_growth, root_tint_weight, moisture_bias, loose_litter_rate;
};
}

public struct SurfaceClipmapSample {
    public float3 albedo;
    public float  roughness;
    public float3 normal;
    public float  height, fertility, moisture, sun_exposure;
};

public struct BiomeFieldEval {
    public float  path_mask, height_m, slope, cavity, moisture, sun_exposure;
    public float3 normal_geo;
};

public struct ClipmapBakeParams {
    public float2 origin_xz;
    public float  span_m;
    public uint   tex_size, seed;
    public float  wetness, puddle_level, _pad0;
};

public biome.MaterialEcoTraits biome_material_eco_traits(uint mat_id) {
    biome.MaterialEcoTraits t;
    if (mat_id == 0u) {
        t.soil_fertility = 0.00f; t.crevice_growth = 0.00f; t.root_tint_weight = 0.00f;
        t.moisture_bias  = 0.12f; t.loose_litter_rate = 0.05f;
    } else if (mat_id == 1u) {
        t.soil_fertility = 0.66f; t.crevice_growth = 0.84f; t.root_tint_weight = 0.78f;
        t.moisture_bias  = 0.45f; t.loose_litter_rate = 0.35f;
    } else if (mat_id == 2u) {
        t.soil_fertility = 0.94f; t.crevice_growth = 0.98f; t.root_tint_weight = 0.90f;
        t.moisture_bias  = 0.84f; t.loose_litter_rate = 0.18f;
    } else {
        t.soil_fertility = 0.88f; t.crevice_growth = 0.76f; t.root_tint_weight = 0.70f;
        t.moisture_bias  = 0.62f; t.loose_litter_rate = 0.95f;
    }
    return t;
}

static uint bf_pcg(uint v) {
    uint s = v * 747796405u + 2891336453u;
    uint w = ((s >> ((s >> 28u) + 4u)) ^ s) * 277803737u;
    return (w >> 22u) ^ w;
}

static float bf_hash21(int2 p, uint seed) {
    uint h = bf_pcg(asuint(p.x) ^ bf_pcg(asuint(p.y) ^ (seed * 0x9E3779B9u)));
    return float(h & 0x00FFFFFFu) * (1.0f / 16777216.0f);
}

static float bf_vnoise2(float2 p, uint seed) {
    int2 i = int2(floor(p));
    float2 f = frac(p), u = f * f * f * (f * (f * 6.0f - 15.0f) + 10.0f);
    float a = bf_hash21(i + int2(0, 0), seed), b = bf_hash21(i + int2(1, 0), seed);
    float c = bf_hash21(i + int2(0, 1), seed), d = bf_hash21(i + int2(1, 1), seed);
    return lerp(lerp(a, b, u.x), lerp(c, d, u.x), u.y);
}

public float bf_fbm2(float2 p, uint seed) {
    float v = 0.0f, a = 0.5f;
    for (int i = 0; i < 4; ++i) {
        v += a * bf_vnoise2(p, seed + uint(i) * 41u);
        p = float2(p.x * 1.62f - p.y * 1.24f, p.x * 1.24f + p.y * 1.62f) + float2(7.3f, 11.7f);
        a *= 0.5f;
    }
    return v;
}

static float bf_ridged2(float2 p, uint seed) {
    float v = 0.0f, a = 0.55f, w = 1.0f;
    for (int i = 0; i < 3; ++i) {
        float n = saturate(1.0f - abs(bf_vnoise2(p, seed + uint(i) * 59u) * 2.0f - 1.0f));
        n = n * n * w; w = clamp(n * 1.8f, 0.15f, 1.0f);
        v += n * a;
        p = float2(p.x * 1.78f - p.y * 1.12f, p.x * 1.12f + p.y * 1.78f) + float2(4.1f, 9.3f);
        a *= 0.48f;
    }
    return saturate(v);
}

public float biome_trail_center_x(float z) {
    return 0.65f * sin(z * 0.25f + 0.30f) + 0.26f * sin(z * 0.56f - 0.90f);
}

static float biome_macro_height(float2 xz, uint seed, out float out_path_dist, out float out_path_mask) {
    float cx = biome_trail_center_x(xz.y);
    float wobble = (bf_fbm2(xz * 0.62f, seed ^ 0x1A2B3C4Du) - 0.5f) * 0.72f;
    out_path_dist = max(abs(xz.x - cx) + wobble * 0.72f, 0.0f);
    float half_w = 0.94f + (bf_vnoise2(float2(xz.y * 0.42f, 1.7f), seed ^ 0x71u) - 0.5f) * 0.30f;
    out_path_mask = 1.0f - smoothstep(half_w * 0.52f, half_w * 1.36f, out_path_dist);

    float crown = exp(-pow(out_path_dist / max(half_w * 0.68f, 0.2f), 2.0f)) * 0.036f;
    float rut   = exp(-pow((out_path_dist - half_w * 0.82f) / 0.28f, 2.0f)) * 0.052f;
    float bank  = smoothstep(half_w * 0.78f, half_w + 3.0f, out_path_dist);
    float asym  = lerp(1.35f, 0.78f, smoothstep(-3.0f, 3.0f, xz.x));
    float bank_h = bank * bank * asym * (0.48f + 0.48f * bf_fbm2(xz * 0.26f, seed ^ 0x55AA33u));
    float slope_z = 0.078f * max(-xz.y + 2.5f, 0.0f) + 0.080f * sin(xz.y * 0.24f + xz.x * 0.12f);
    float swell = (bf_fbm2(xz * 0.68f, seed ^ 0x998877u) - 0.5f) * 0.11f * (1.0f - out_path_mask * 0.60f);
    // Rolling forested valley hills beyond 5.5m from trail (0 impact on close-up trail!)
    float valley_w = smoothstep(5.5f, 42.0f, out_path_dist);
    float valley_h = valley_w * valley_w * (2.6f + 6.5f * bf_fbm2(xz * 0.024f + float2(1.7f, -2.3f), seed ^ 0x771234u));
    return slope_z + crown - rut + bank_h + swell + valley_h;
}

public BiomeFieldEval eval_biome_field(float2 world_xz, uint seed) {
    float pd = 0.0f, pm = 0.0f, dt = 0.0f, pt = 0.0f;
    float h0 = biome_macro_height(world_xz, seed, pd, pm);
    float eps = 0.07f;
    float hx = biome_macro_height(world_xz + float2(eps, 0.0f), seed, dt, pt);
    float hz = biome_macro_height(world_xz + float2(0.0f, eps), seed, dt, pt);
    float3 n_geo = normalize(float3(-(hx - h0) / eps, 1.0f, -(hz - h0) / eps));

    float h_avg = 0.25f * (
        biome_macro_height(world_xz + float2(0.28f, 0.0f), seed, dt, pt) +
        biome_macro_height(world_xz - float2(0.28f, 0.0f), seed, dt, pt) +
        biome_macro_height(world_xz + float2(0.0f, 0.28f), seed, dt, pt) +
        biome_macro_height(world_xz - float2(0.0f, 0.28f), seed, dt, pt)
    );
    float cavity = saturate((h_avg - h0) * 7.5f + smoothstep(0.55f, 1.10f, pd) * (1.0f - smoothstep(1.10f, 1.55f, pd)) * 0.55f);
    float moist_n = bf_fbm2(world_xz * 0.42f + float2(3.1f, -5.4f), seed ^ 0x334455u);
    float moisture = saturate(0.25f + cavity * 0.58f + (moist_n - 0.40f) * 0.50f);
    float canopy = bf_fbm2(world_xz * 0.36f + float2(-1.8f, 2.1f), seed ^ 0xCAFEBABEu);
    float sun_exp = saturate(lerp(0.16f, 1.00f, smoothstep(0.20f, 0.64f, canopy + pm * 0.16f)));

    BiomeFieldEval o = { pm, h0, n_geo.y, cavity, moisture, sun_exp, n_geo };
    return o;
}

public float eval_biome_moisture_fast(float2 world_xz, uint seed) {
    return saturate(0.30f + (bf_fbm2(world_xz * 0.42f + float2(3.1f, -5.4f), seed ^ 0x334455u) - 0.40f) * 0.50f);
}

public float eval_biome_sun_fast(float2 world_xz, uint seed) {
    float pm = 1.0f - smoothstep(0.65f, 1.35f, abs(world_xz.x - biome_trail_center_x(world_xz.y)));
    float c  = bf_fbm2(world_xz * 0.36f + float2(-1.8f, 2.1f), seed ^ 0xCAFEBABEu);
    return saturate(lerp(0.16f, 1.00f, smoothstep(0.20f, 0.64f, c + pm * 0.16f)));
}

public float eval_biome_path_fast(float2 world_xz, uint seed) {
    float cx = biome_trail_center_x(world_xz.y);
    float w  = (bf_fbm2(world_xz * 0.62f, seed ^ 0x1A2B3C4Du) - 0.5f) * 0.72f;
    return 1.0f - smoothstep(0.52f, 1.32f, max(abs(world_xz.x - cx) + w * 0.72f, 0.0f));
}

// Evaluates full Layer 1 biome material (R3: mineral rock grain, irregular worn slabs, desaturated olive moss + humus joints).
public SurfaceClipmapSample eval_biome_surface(float2 world_xz, uint seed, float wetness_g, float puddle_g) {
    BiomeFieldEval bf = eval_biome_field(world_xz, seed);
    float3 p_world = float3(world_xz.x, bf.height_m, world_xz.y);

    // Dual-scale irregular warp: breaks periodic FFT AND carves worn irregular medieval flagstone edges!
    float2 warp_m = float2(
        bf_fbm2(world_xz * 0.48f + float2(1.3f, 4.7f), seed ^ 0xA1B2u) - 0.5f,
        bf_fbm2(world_xz * 0.48f + float2(8.1f, 2.3f), seed ^ 0xC3D4u) - 0.5f
    ) * 0.26f;
    float2 warp_edge = float2(
        bf_fbm2(world_xz * 3.4f + float2(2.7f, 6.1f), seed ^ 0x7711u) - 0.5f,
        bf_fbm2(world_xz * 3.4f + float2(9.4f, 1.9f), seed ^ 0x8822u) - 0.5f
    ) * 0.048f;
    float3 p_mat = float3(world_xz.x + warp_m.x * 0.35f, world_xz.y + warp_m.y * 0.35f, 0.0f);
    float3 p_cob = float3((world_xz.x + warp_m.x + warp_edge.x) * 0.50f, (world_xz.y + warp_m.y + warp_edge.y) * 0.50f, 0.0f);

    CobblestoneParams cob_p = defaultCobblestoneParams(seed + 11u);
    cob_p.stone_scale_m = 0.148f; cob_p.joint_width_m = 0.028f; cob_p.joint_depth_m = 0.020f;
    cob_p.warmth = 0.70f; cob_p.wear_polish = 0.44f; cob_p.edge_chip = 0.98f;
    CobblestoneSample cob = evalCobblestone(p_cob, cob_p);

    DirtGravelParams dirt_p = defaultDirtGravelParams(seed + 23u);
    dirt_p.gravel_scale_m = 0.056f; dirt_p.fine_gravel_scale_m = 0.020f;
    dirt_p.gravel_coverage = 0.58f; dirt_p.soil_dryness = 0.90f; dirt_p.warmth = 0.78f;
    DirtGravelSample dirt = evalDirtGravel(p_mat, dirt_p);

    MossParams moss_p = defaultMossParams(seed + 37u);
    moss_p.cushion_scale_m = 0.12f; moss_p.rosette_scale_m = 0.044f;
    moss_p.moss_coverage = 0.88f; moss_p.moisture = saturate(0.45f + bf.moisture * 0.40f);
    moss_p.tip_dryness = 0.36f;
    MossSample moss = evalMoss(p_mat, moss_p);

    ForestFloorParams ff_p = defaultForestFloorParams(seed + 53u);
    ff_p.leaf_scale_m = 0.12f; ff_p.moisture = saturate(0.48f + bf.moisture * 0.35f);
    ff_p.autumn_warmth = 0.88f;
    ForestFloorSample ff = evalForestFloor(p_mat, ff_p);

    // High-frequency mineral rock grain + internal hairline micro-fissures + per-stone temp/lichen variation
    float grain_c = bf_fbm2(world_xz * 18.0f, seed ^ 0x3141u);
    float grain_x = bf_fbm2(world_xz * 18.0f + float2(0.15f, 0.0f), seed ^ 0x3141u) - grain_c;
    float grain_z = bf_fbm2(world_xz * 18.0f + float2(0.0f, 0.15f), seed ^ 0x3141u) - grain_c;
    float ridged_r = bf_ridged2(world_xz * 8.5f, seed ^ 0x2718u);
    float micro_crack = smoothstep(0.76f, 0.94f, ridged_r) * cob.semantic_masks.x;
    float stone_temp = bf_vnoise2(world_xz * 1.85f + warp_m * 1.4f, seed ^ 0x517Cu);
    float lichen = smoothstep(0.68f, 0.86f, bf_fbm2(world_xz * 3.8f + float2(4.2f, -3.1f), seed ^ 0x9933u)) * cob.semantic_masks.x;

    float h_cob  = saturate((cob.height_m + 0.020f) / 0.030f + (grain_c - 0.5f) * 0.07f - micro_crack * 0.14f);
    float h_dirt = saturate((dirt.height_m + 0.012f) / 0.024f);
    float h_moss = saturate((moss.height_m + 0.010f) / 0.022f);
    float h_ff   = saturate((ff.height_m + 0.012f) / 0.024f);

    // 1) Rich dark damp humus/dirt + high-relief forest leaf litter on shoulders & inside joints
    float ff_mask = saturate((1.0f - bf.path_mask) * 0.86f + (1.0f - bf.sun_exposure) * 0.24f);
    float w_ff = sb_height_blend(h_dirt, h_ff, ff_mask, 0.055f);
    float3 warm_dirt = dirt.albedo_linear.rgb * float3(0.56f, 0.45f, 0.34f);
    float3 rich_ff   = ff.albedo_linear.rgb * float3(0.60f, 0.50f, 0.38f);
    float3 base_alb  = lerp(warm_dirt, rich_ff, w_ff);
    // Preserve waxy damp autumn leaf roughness [0.48..0.82] so raking sunlight reveals 3D leaf curl & veins!
    float  base_rgh  = lerp(max(dirt.roughness, 0.84f), clamp(ff.roughness, 0.48f, 0.82f), w_ff);
    float  base_h01  = lerp(h_dirt, h_ff, w_ff);
    float3 base_sg   = lerp(float3(dirt.gradient_xyz_mag.x, 0.0f, dirt.gradient_xyz_mag.y) * 0.68f,
                            float3(ff.gradient_xyz_mag.x,   0.0f, ff.gradient_xyz_mag.y) * 1.24f, w_ff);
    float  base_ao   = lerp(1.0f - dirt.semantic_masks.w * 0.48f, lerp(0.52f, 1.0f, ff.semantic_masks.w), w_ff);

    // 2) Worn irregular medieval flagstones with fluid organic soil/leaf-litter edge encroachment
    float edge_brk = bf_fbm2(world_xz * 0.92f, seed ^ 0x4488CCu);
    float edge_hi  = bf_fbm2(world_xz * 2.45f + float2(3.7f, -5.1f), seed ^ 0x918273u);
    float shoulder_w = smoothstep(0.05f, 0.78f, 1.0f - bf.path_mask);
    float cob_mask = saturate(bf.path_mask * 1.24f + (edge_brk - 0.50f) * 0.82f + (edge_hi - 0.50f) * 0.36f - 0.14f);
    float w_cob = sb_height_blend(base_h01, h_cob, cob_mask, lerp(0.032f, 0.135f, shoulder_w));
    // Dirt & fallen leaves organically creep onto the outer 25% of border stones
    float edge_creep = shoulder_w * smoothstep(0.32f, 0.74f, edge_hi * 0.65f + (1.0f - h_cob) * 0.35f) * 0.68f;
    w_cob *= (1.0f - edge_creep);

    float3 temp_tint = lerp(float3(0.84f, 0.88f, 0.94f), lerp(float3(1.08f, 0.98f, 0.82f), float3(1.12f, 0.92f, 0.70f), smoothstep(0.55f, 0.92f, stone_temp)), smoothstep(0.15f, 0.65f, stone_temp));
    float3 stone_alb = cob.albedo_linear.rgb * temp_tint * (0.72f + (grain_c - 0.5f) * 0.24f) + float3(cob.semantic_masks.z * 0.06f);
    stone_alb = lerp(stone_alb, float3(0.24f, 0.27f, 0.21f), lichen * 0.42f); // subtle pale weathered lichen
    stone_alb *= (1.0f - micro_crack * 0.48f); // dark cavity micro-fissures

    float3 trail_alb = lerp(base_alb, stone_alb, w_cob);
    float  trail_rgh = lerp(base_rgh, clamp(cob.roughness + (grain_c - 0.5f) * 0.18f + micro_crack * 0.15f, 0.58f, 0.92f), w_cob);
    float  trail_h01 = lerp(base_h01, h_cob, w_cob);
    float  edge_boost = lerp(0.95f, 1.55f, saturate(cob.semantic_masks.z + cob.semantic_masks.w));
    float3 rock_sg = float3(cob.gradient_xyz_mag.x, 0.0f, cob.gradient_xyz_mag.y) * edge_boost
                   + float3(grain_x, 0.0f, grain_z) * (2.8f * cob.semantic_masks.x);
    float3 trail_sg  = lerp(base_sg, rock_sg, w_cob);
    float  trail_ao  = lerp(base_ao, (1.0f - cob.semantic_masks.w * 0.74f) * (1.0f - micro_crack * 0.42f), w_cob);

    // 3) Organic desaturated olive-moss mixed with 30% dark humus/dirt/leaf-litter inside stone joints!
    float stone_joint   = cob.semantic_masks.y;
    float stone_top_raw = cob.semantic_masks.x * w_cob;
    float moss_patch    = bf_fbm2(world_xz * 0.95f + float2(5.2f, -2.9f), seed ^ 0xBEEF11u);
    float humus_break   = smoothstep(0.32f, 0.68f, bf_fbm2(world_xz * 2.6f + float2(-3.7f, 6.4f), seed ^ 0xCAFE55u));
    float margin_band   = smoothstep(0.06f, 0.58f, 1.0f - bf.path_mask) * smoothstep(0.02f, 0.88f, bf.path_mask + 0.35f);
    float moss_mask     = saturate(
        stone_joint * w_cob * (0.48f + 0.42f * moss_patch) * lerp(0.38f, 1.0f, humus_break) +
        margin_band * (0.38f + 0.42f * moss_patch) +
        (1.0f - bf.path_mask) * 0.34f * moss_patch
    );
    moss_mask *= lerp(1.0f, 0.24f * smoothstep(0.45f, 0.82f, moss_patch), smoothstep(0.25f, 0.75f, stone_top_raw));
    float w_moss = sb_height_blend(trail_h01, h_moss, moss_mask, 0.055f);

    // Desaturate moss to natural muted olive/forest-moss (eliminates neon-green joints!)
    float moss_luma = dot(moss.albedo_linear.rgb, float3(0.2126f, 0.7152f, 0.0722f));
    float3 olive_moss = lerp(float3(moss_luma), moss.albedo_linear.rgb, 0.60f) * float3(0.72f, 0.76f, 0.44f);
    float3 joint_humus = lerp(rich_ff * 0.68f, olive_moss, saturate(humus_break * 0.78f + 0.15f));
    float3 alb = lerp(trail_alb, joint_humus, w_moss);
    float  rgh = lerp(trail_rgh, max(moss.roughness, 0.88f), w_moss);
    float  h01 = lerp(trail_h01, h_moss, w_moss);
    float3 sg  = lerp(trail_sg, float3(moss.gradient_xyz_mag.x, 0.0f, moss.gradient_xyz_mag.y) * 0.52f, w_moss);
    // Deep Contact AO right along the stone-moss joint seam
    float joint_seam_ao = 1.0f - smoothstep(0.08f, 0.60f, cob.semantic_masks.w * w_cob) * 0.42f;
    float ao = lerp(trail_ao, lerp(0.44f, 1.0f, moss.semantic_masks.w), w_moss) * joint_seam_ao;
    float3 n_world = normalize(bf.normal_geo - sg * 0.92f);

    // 4) Physical Wetness & Puddle Sheen STRICTLY in damp trail ruts & deep crevices
    WetnessSample ws = { alb, rgh, n_world, 0.0f, h01, ao, 0.036f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f };
    float rut_wet = saturate(bf.cavity * 1.15f + stone_joint * w_cob * 0.48f) * smoothstep(0.22f, 0.72f, bf.path_mask);
    WetnessParams wp = defaultWetnessParams();
    wp.wetness = saturate(wetness_g * rut_wet);
    wp.puddle_level = saturate(puddle_g * rut_wet * (1.0f - stone_top_raw * 0.95f));
    wp.porosity = lerp(0.86f, 0.36f, stone_top_raw); wp.slope_puddle_min = 0.88f; wp.ripple_strength = 0.08f; wp.height_span_mm = 24.0f;
    sw_apply_wetness_puddle(ws, wp, p_world, bf.normal_geo);

    // 5) Ecological Fertility — HARD RULE: strictly 0.0 on solid stone tops!
    biome.MaterialEcoTraits eco_cob = biome_material_eco_traits(0u), eco_dirt = biome_material_eco_traits(1u);
    biome.MaterialEcoTraits eco_moss = biome_material_eco_traits(2u), eco_ff = biome_material_eco_traits(3u);
    float w_dirt_eff = (1.0f - w_ff) * (1.0f - w_cob) * (1.0f - w_moss);
    float w_ff_eff = w_ff * (1.0f - w_cob) * (1.0f - w_moss), w_cob_eff = w_cob * (1.0f - w_moss);
    float base_fert = w_cob_eff * eco_cob.soil_fertility + w_dirt_eff * eco_dirt.soil_fertility
                    + w_moss * eco_moss.soil_fertility + w_ff_eff * eco_ff.soil_fertility;
    float crevice_fert = smoothstep(0.28f, 0.74f, stone_joint) * w_cob * (eco_moss.crevice_growth * 0.72f + eco_dirt.crevice_growth * 0.28f);
    float fertility = saturate(base_fert + crevice_fert * 0.98f)
                    * (1.0f - smoothstep(0.10f, 0.26f, stone_top_raw)) * (1.0f - smoothstep(0.38f, 0.72f, ws.puddle_mask));

    SurfaceClipmapSample out_s = {
        clamp(ws.albedo * lerp(0.48f, 1.0f, ws.ao), float3(0.008f), float3(0.92f)),
        clamp(ws.roughness, 0.04f, 0.98f), normalize(ws.normal_world),
        bf.height_m + (h01 - 0.45f) * 0.044f, fertility, bf.moisture, bf.sun_exposure
    };
    return out_s;
}

public SurfaceClipmapSample sample_surface_clipmap(
    Texture2D<float4> clip_tex0, Texture2D<float4> clip_tex1, SamplerState lin_samp,
    float2 world_xz, float2 origin_xz, float inv_span_m, uint seed
) {
    float2 uv = saturate((world_xz - origin_xz) * inv_span_m);
    float4 t0 = clip_tex0.SampleLevel(lin_samp, uv, 0.0f), t1 = clip_tex1.SampleLevel(lin_samp, uv, 0.0f);
    float nx = clamp(t1.g, -0.95f, 0.95f), nz = clamp(t1.b, -0.95f, 0.95f);
    SurfaceClipmapSample s = {
        float3(lod_srgb_to_linear_h(half3(t0.rgb))), max(t0.a, 0.04f),
        normalize(float3(nx, sqrt(max(1.0f - nx * nx - nz * nz, 0.04f)), nz)),
        t1.r, saturate(t1.a), eval_biome_moisture_fast(world_xz, seed), eval_biome_sun_fast(world_xz, seed)
    };
    return s;
}

// Rule 5 (10m -> 2km): Matches mid/distant F_v3 fertile ground albedo 1:1 with grass canopy + wind wave modulation
public float3 biome_eval_far_grass_match(
    float3 ground_alb, float fertility, float dist_m, float2 world_xz,
    float2 wind_dir, float wind_str, float time_s, uint seed, out float out_wave_lum
) {
    out_wave_lum = 1.0f;
    if (dist_m <= 10.0f || fertility <= 0.22f) return ground_alb;
    float far_w = smoothstep(10.0f, 36.0f, dist_m) * smoothstep(0.22f, 0.64f, fertility);
    float patch_v = bf_vnoise2(world_xz * 0.065f + float2(3.1f, -2.7f), seed ^ 0x4F2A11u);
    float micro_v = bf_vnoise2(world_xz * 0.42f + float2(-5.2f, 1.9f), seed ^ 0x9B3C77u);
    float3 grass_avg = lerp(float3(0.018f, 0.042f, 0.009f), float3(0.050f, 0.074f, 0.015f), patch_v)
                     * (0.78f + 0.44f * micro_v);
    float wave = sin(dot(world_xz, wind_dir) * 0.24f + time_s * 1.45f) * 0.5f + 0.5f;
    float wave2 = sin(dot(world_xz, float2(-wind_dir.y, wind_dir.x)) * 0.14f + time_s * 0.9f) * 0.5f + 0.5f;
    out_wave_lum = lerp(1.0f, 0.88f + 0.24f * (wave * 0.7f + wave2 * 0.3f) * saturate(wind_str * 4.0f), far_w);
    return lerp(ground_alb, grass_avg * out_wave_lum, far_w * 0.94f);
}

[shader("compute")] [numthreads(8, 8, 1)]
public void cs_bake_surface_clipmap(
    uint3 tid : SV_DispatchThreadID, ConstantBuffer<ClipmapBakeParams> p,
    RWTexture2D<float4> out_tex0, RWTexture2D<float4> out_tex1
) {
    if (tid.x >= p.tex_size || tid.y >= p.tex_size) return;
    float2 world_xz = p.origin_xz + ((float2(tid.xy) + 0.5f) / float(p.tex_size)) * p.span_m;
    SurfaceClipmapSample s = eval_biome_surface(world_xz, p.seed, p.wetness, p.puddle_level);
    out_tex0[tid.xy] = float4(lod_linear_to_srgb(s.albedo), s.roughness);
    out_tex1[tid.xy] = float4(s.height, s.normal.x, s.normal.z, s.fertility);
}
