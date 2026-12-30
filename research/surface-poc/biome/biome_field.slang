// Bob Procedural Biome Generation — Layer 1 (Onda 4): Data-Driven Biome Field & ContactStamp 48B
// 100% driven by BiomeRecipe (256B): zero hardcoded biome branches. Reuses F_v3 materials
// (cobblestone, dirt_gravel, moss, forest_floor, granite, alpine_snow) + deform_stamp.slang directly.
// Targets: Metal MSL (macOS), Vulkan SPIR-V, D3D12 HLSL SM 6.0 (Windows). MIT/Apache-2.0.

module biome_field;

import biome_recipe;
import surface_blend;
import surface_wetness;
import surface_lod;
import cobblestone_flagstone;
import dirt_gravel;
import forest_floor_leaf_litter;
import granite;
import moss_r3_bridge;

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
    public float  wetness, puddle_level;
    public uint   stamp_count;
};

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

static float biome_macro_height(float2 xz, uint seed, float relief_scale, out float out_path_dist, out float out_path_mask) {
    float cx = biome_trail_center_x(xz.y);
    float wobble = (bf_fbm2(xz * 0.62f, seed ^ 0x1A2B3C4Du) - 0.5f) * 0.72f;
    out_path_dist = max(abs(xz.x - cx) + wobble * 0.72f, 0.0f);
    float half_w = 0.94f + (bf_vnoise2(float2(xz.y * 0.42f, 1.7f), seed ^ 0x71u) - 0.5f) * 0.30f;
    out_path_mask = 1.0f - smoothstep(half_w * 0.52f, half_w * 1.36f, out_path_dist);

    float crown = exp(-pow(out_path_dist / max(half_w * 0.68f, 0.2f), 2.0f)) * 0.036f;
    float rut   = exp(-pow((out_path_dist - half_w * 0.82f) / 0.28f, 2.0f)) * 0.052f;
    float bank  = smoothstep(half_w * 0.78f, half_w + 3.0f, out_path_dist);
    float asym  = lerp(1.35f, 0.78f, smoothstep(-3.0f, 3.0f, xz.x));
    float bank_h = bank * bank * asym * (0.48f + 0.48f * bf_fbm2(xz * 0.26f, seed ^ 0x55AA33u)) * relief_scale;
    float slope_z = 0.078f * max(-xz.y + 2.5f, 0.0f) + 0.080f * sin(xz.y * 0.24f + xz.x * 0.12f);
    float swell = (bf_fbm2(xz * 0.68f, seed ^ 0x998877u) - 0.5f) * 0.11f * (1.0f - out_path_mask * 0.60f);

    // Extra ridged crags strictly proportional to (relief_scale - 1.0), so relief_scale=1.0 is bit-identical to Forest
    float ridge_extra = max(relief_scale - 1.0f, 0.0f);
    float crag = 0.0f;
    if (ridge_extra > 0.01f) {
        float crag_m = smoothstep(2.1f, 7.8f, out_path_dist);
        float cliff_r = bf_ridged2(xz * 0.16f + float2(1.4f, -2.1f), seed ^ 0xA1B2C3u);
        float ledge_r = bf_fbm2(xz * 0.44f + float2(-3.2f, 1.7f), seed ^ 0xD4E5F6u);
        crag = crag_m * ridge_extra * (cliff_r * 2.10f + (ledge_r - 0.45f) * 0.70f);
    }

    float valley_w = smoothstep(5.5f, 42.0f, out_path_dist);
    float valley_h = valley_w * valley_w * (2.6f + 6.5f * bf_fbm2(xz * 0.024f + float2(1.7f, -2.3f), seed ^ 0x771234u))
                   * lerp(1.0f, 1.95f, saturate(ridge_extra * 0.75f));
    return slope_z + crown - rut + bank_h + swell + crag + valley_h;
}

public BiomeFieldEval eval_biome_field(float2 world_xz, uint seed, BiomeRecipe r) {
    float rel = max(r.terrain_cover_rules.z, 0.5f);
    float pd = 0.0f, pm = 0.0f, dt = 0.0f, pt = 0.0f;
    float h0 = biome_macro_height(world_xz, seed, rel, pd, pm);
    float eps = 0.07f;
    float hx = biome_macro_height(world_xz + float2(eps, 0.0f), seed, rel, dt, pt);
    float hz = biome_macro_height(world_xz + float2(0.0f, eps), seed, rel, dt, pt);
    float3 n_geo = normalize(float3(-(hx - h0) / eps, 1.0f, -(hz - h0) / eps));

    float h_avg = 0.25f * (
        biome_macro_height(world_xz + float2(0.28f, 0.0f), seed, rel, dt, pt) +
        biome_macro_height(world_xz - float2(0.28f, 0.0f), seed, rel, dt, pt) +
        biome_macro_height(world_xz + float2(0.0f, 0.28f), seed, rel, dt, pt) +
        biome_macro_height(world_xz - float2(0.0f, 0.28f), seed, rel, dt, pt)
    );
    float cavity = saturate((h_avg - h0) * 7.5f + smoothstep(0.55f, 1.10f, pd) * (1.0f - smoothstep(1.10f, 1.55f, pd)) * 0.55f);
    float moist_n = bf_fbm2(world_xz * 0.42f + float2(3.1f, -5.4f), seed ^ 0x334455u);
    float moisture = saturate(r.eco_env_rules.x * 0.45f + cavity * 0.58f + (moist_n - 0.40f) * 0.50f);
    float canopy = bf_fbm2(world_xz * 0.36f + float2(-1.8f, 2.1f), seed ^ 0xCAFEBABEu);
    float sun_exp = saturate(lerp(r.eco_env_rules.y, 1.00f, smoothstep(0.20f, 0.64f, canopy + pm * 0.16f)));

    BiomeFieldEval o = { pm, h0, n_geo.y, cavity, moisture, sun_exp, n_geo };
    return o;
}

public float eval_biome_moisture_fast(float2 world_xz, uint seed) {
    return saturate(0.30f + (bf_fbm2(world_xz * 0.42f + float2(3.1f, -5.4f), seed ^ 0x334455u) - 0.40f) * 0.50f);
}

public float eval_biome_sun_fast(float2 world_xz, uint seed, float sun_canopy_min = 0.16f) {
    float pm = 1.0f - smoothstep(0.65f, 1.35f, abs(world_xz.x - biome_trail_center_x(world_xz.y)));
    float c  = bf_fbm2(world_xz * 0.36f + float2(-1.8f, 2.1f), seed ^ 0xCAFEBABEu);
    return saturate(lerp(sun_canopy_min, 1.00f, smoothstep(0.20f, 0.64f, c + pm * 0.16f)));
}

public float eval_biome_path_fast(float2 world_xz, uint seed) {
    float cx = biome_trail_center_x(world_xz.y);
    float w  = (bf_fbm2(world_xz * 0.62f, seed ^ 0x1A2B3C4Du) - 0.5f) * 0.72f;
    return 1.0f - smoothstep(0.52f, 1.32f, max(abs(world_xz.x - cx) + w * 0.72f, 0.0f));
}

struct SlotSample {
    float3 albedo;
    float  roughness, height01, ao, top_mask, joint_mask;
    float3 grad_xz;
};

static SlotSample bf_eval_slot_mat(uint mat_id, float2 world_xz, float3 p_mat, float3 p_cob, float2 warp_m, BiomeFieldEval bf, uint seed) {
    SlotSample s = { float3(0.2f), 0.8f, 0.5f, 1.0f, 0.0f, 0.0f, float3(0.0f) };
    if (mat_id == BMAT_COBBLESTONE) {
        CobblestoneParams cp = defaultCobblestoneParams(seed + 11u);
        cp.stone_scale_m = 0.148f; cp.joint_width_m = 0.028f; cp.joint_depth_m = 0.020f;
        cp.warmth = 0.70f; cp.wear_polish = 0.44f; cp.edge_chip = 0.98f;
        CobblestoneSample c = evalCobblestone(p_cob, cp);
        float gc = bf_fbm2(world_xz * 18.0f, seed ^ 0x3141u);
        float gx = bf_fbm2(world_xz * 18.0f + float2(0.15f, 0.0f), seed ^ 0x3141u) - gc;
        float gz = bf_fbm2(world_xz * 18.0f + float2(0.0f, 0.15f), seed ^ 0x3141u) - gc;
        float mc = smoothstep(0.76f, 0.94f, bf_ridged2(world_xz * 8.5f, seed ^ 0x2718u)) * c.semantic_masks.x;
        float st = bf_vnoise2(world_xz * 1.85f + warp_m * 1.4f, seed ^ 0x517Cu);
        float lc = smoothstep(0.68f, 0.86f, bf_fbm2(world_xz * 3.8f + float2(4.2f, -3.1f), seed ^ 0x9933u)) * c.semantic_masks.x;
        float3 tt = lerp(float3(0.84f, 0.88f, 0.94f), lerp(float3(1.08f, 0.98f, 0.82f), float3(1.12f, 0.92f, 0.70f), smoothstep(0.55f, 0.92f, st)), smoothstep(0.15f, 0.65f, st));
        float3 sa = c.albedo_linear.rgb * tt * (0.72f + (gc - 0.5f) * 0.24f) + float3(c.semantic_masks.z * 0.06f);
        s.albedo = lerp(sa, float3(0.24f, 0.27f, 0.21f), lc * 0.42f) * (1.0f - mc * 0.48f);
        s.roughness = clamp(c.roughness + (gc - 0.5f) * 0.18f + mc * 0.15f, 0.58f, 0.92f);
        s.height01 = saturate((c.height_m + 0.020f) / 0.030f + (gc - 0.5f) * 0.07f - mc * 0.14f);
        s.ao = (1.0f - c.semantic_masks.w * 0.74f) * (1.0f - mc * 0.42f);
        float eb = lerp(0.95f, 1.55f, saturate(c.semantic_masks.z + c.semantic_masks.w));
        s.grad_xz = float3(c.gradient_xyz_mag.x, 0.0f, c.gradient_xyz_mag.y) * eb + float3(gx, 0.0f, gz) * (2.8f * c.semantic_masks.x);
        s.top_mask = c.semantic_masks.x; s.joint_mask = c.semantic_masks.y;
    } else if (mat_id == BMAT_DIRT_GRAVEL) {
        DirtGravelParams dp = defaultDirtGravelParams(seed + 23u);
        dp.gravel_scale_m = 0.056f; dp.fine_gravel_scale_m = 0.020f; dp.gravel_coverage = 0.58f; dp.soil_dryness = 0.90f; dp.warmth = 0.78f;
        DirtGravelSample d = evalDirtGravel(p_mat, dp);
        s.albedo = d.albedo_linear.rgb * float3(0.56f, 0.45f, 0.34f);
        s.roughness = max(d.roughness, 0.84f);
        s.height01 = saturate((d.height_m + 0.012f) / 0.024f);
        s.ao = 1.0f - d.semantic_masks.w * 0.48f;
        s.grad_xz = float3(d.gradient_xyz_mag.x, 0.0f, d.gradient_xyz_mag.y) * 0.68f;
    } else if (mat_id == BMAT_MOSS) {
        MossParams mp = defaultMossParams(seed + 37u);
        mp.cushion_scale_m = 0.12f; mp.rosette_scale_m = 0.044f; mp.moss_coverage = 0.88f;
        mp.moisture = saturate(0.45f + bf.moisture * 0.40f); mp.tip_dryness = 0.36f;
        MossSample m = evalMoss(p_mat, mp);
        float ml = dot(m.albedo_linear.rgb, float3(0.2126f, 0.7152f, 0.0722f));
        s.albedo = lerp(float3(ml), m.albedo_linear.rgb, 0.60f) * float3(0.72f, 0.76f, 0.44f);
        s.roughness = max(m.roughness, 0.88f);
        s.height01 = saturate((m.height_m + 0.010f) / 0.022f);
        s.ao = lerp(0.44f, 1.0f, m.semantic_masks.w);
        s.grad_xz = float3(m.gradient_xyz_mag.x, 0.0f, m.gradient_xyz_mag.y) * 0.52f;
    } else if (mat_id == BMAT_FOREST_FLOOR) {
        ForestFloorParams fp = defaultForestFloorParams(seed + 53u);
        fp.leaf_scale_m = 0.12f; fp.moisture = saturate(0.48f + bf.moisture * 0.35f); fp.autumn_warmth = 0.88f;
        ForestFloorSample ff = evalForestFloor(p_mat, fp);
        s.albedo = ff.albedo_linear.rgb * float3(0.60f, 0.50f, 0.38f);
        s.roughness = clamp(ff.roughness, 0.48f, 0.82f);
        s.height01 = saturate((ff.height_m + 0.012f) / 0.024f);
        s.ao = lerp(0.52f, 1.0f, ff.semantic_masks.w);
        s.grad_xz = float3(ff.gradient_xyz_mag.x, 0.0f, ff.gradient_xyz_mag.y) * 1.24f;
    } else if (mat_id == BMAT_GRANITE) {
        GraniteParams gp = defaultGraniteParams(seed + 71u);
        gp.fracture_scale_m = 0.18f; gp.warmth = 0.38f;
        GraniteSample g = evalGranite(float3(world_xz.x * 0.55f, bf.height_m * 0.55f, world_xz.y * 0.55f), gp);
        float ridge_v = bf_ridged2(world_xz * 1.6f, seed ^ 0x68A4u);
        s.albedo = g.albedo_linear.rgb * lerp(float3(0.58f, 0.61f, 0.66f), float3(0.76f, 0.75f, 0.74f), ridge_v);
        s.roughness = clamp(g.roughness, 0.68f, 0.94f);
        s.height01 = saturate((g.height_m + 0.018f) / 0.036f);
        s.ao = lerp(0.46f, 1.0f, 1.0f - g.semantic_masks.w * 0.65f);
        s.grad_xz = float3(g.gradient_xyz_mag.x, 0.0f, g.gradient_xyz_mag.z) * 1.15f;
        s.top_mask = 1.0f;
    } else { // BMAT_ALPINE_SNOW (rotated non-periodic warp + crisp crystalline snow micro-grain!)
        float2 rot_xz = float2(world_xz.x * 0.80f - world_xz.y * 0.60f, world_xz.x * 0.60f + world_xz.y * 0.80f);
        float2 snow_warp = float2(
            bf_fbm2(world_xz * 0.14f + float2(2.1f, -3.7f), seed ^ 0x5A11u) - 0.5f,
            bf_fbm2(world_xz * 0.14f + float2(-4.3f, 1.9f), seed ^ 0x5A22u) - 0.5f
        ) * 1.45f + warp_m * 1.15f;
        float2 suv = frac(rot_xz * 0.11f + snow_warp);
        AlpineSnowSample sn = bridge_eval_alpine_snow(suv, seed + 89u);
        float macro_s = bf_fbm2(world_xz * 0.55f + float2(7.1f, -2.3f), seed ^ 0x5A33u);
        float micro_s = bf_fbm2(world_xz * 9.5f + float2(-1.7f, 4.3f), seed ^ 0x5A44u);
        float cryst_s = bf_vnoise2(world_xz * 34.0f + warp_m * 8.0f, seed ^ 0x5A66u);
        s.albedo = clamp(sn.albedo * lerp(0.84f, 1.06f, macro_s * 0.50f + micro_s * 0.30f + cryst_s * 0.20f), float3(0.62f), float3(0.92f));
        s.roughness = clamp(lerp(sn.roughness, 0.28f, smoothstep(0.82f, 0.96f, cryst_s)), 0.24f, 0.90f);
        s.height01 = saturate((sn.height_mm + 24.0f) / 48.0f + (micro_s - 0.5f) * 0.08f);
        s.ao = sn.ao;
        float gx_s = bf_fbm2(world_xz * 5.4f + float2(0.08f, 0.0f), seed ^ 0x5A55u) - bf_fbm2(world_xz * 5.4f, seed ^ 0x5A55u);
        float gz_s = bf_fbm2(world_xz * 5.4f + float2(0.0f, 0.08f), seed ^ 0x5A55u) - bf_fbm2(world_xz * 5.4f, seed ^ 0x5A55u);
        s.grad_xz = sn.grad_xz * 0.32f + float3(gx_s, 0.0f, gz_s) * 1.65f;
    }
    return s;
}

// 100% Data-Driven Layer 1 biome surface evaluator + real ContactStamp 48B deformation!
public SurfaceClipmapSample eval_biome_surface(
    float2 world_xz, uint seed, float wetness_g, float puddle_g,
    BiomeRecipe r, StructuredBuffer<BiomeContactStamp> stamps, uint stamp_count
) {
    BiomeFieldEval bf = eval_biome_field(world_xz, seed, r);
    float3 p_world = float3(world_xz.x, bf.height_m, world_xz.y);
    float2 warp_m = float2(
        bf_fbm2(world_xz * 0.48f + float2(1.3f, 4.7f), seed ^ 0xA1B2u) - 0.5f,
        bf_fbm2(world_xz * 0.48f + float2(8.1f, 2.3f), seed ^ 0xC3D4u) - 0.5f
    ) * 0.26f;
    float2 warp_e = float2(
        bf_fbm2(world_xz * 3.4f + float2(2.7f, 6.1f), seed ^ 0x7711u) - 0.5f,
        bf_fbm2(world_xz * 3.4f + float2(9.4f, 1.9f), seed ^ 0x8822u) - 0.5f
    ) * 0.048f;
    float3 p_mat = float3(world_xz.x + warp_m.x * 0.35f, world_xz.y + warp_m.y * 0.35f, 0.0f);
    float3 p_cob = float3((world_xz.x + warp_m.x + warp_e.x) * 0.50f, (world_xz.y + warp_m.y + warp_e.y) * 0.50f, 0.0f);

    SlotSample s0 = bf_eval_slot_mat(r.slot_mat_ids.x, world_xz, p_mat, p_cob, warp_m, bf, seed);
    SlotSample s1 = bf_eval_slot_mat(r.slot_mat_ids.y, world_xz, p_mat, p_cob, warp_m, bf, seed);
    SlotSample s2 = bf_eval_slot_mat(r.slot_mat_ids.z, world_xz, p_mat, p_cob, warp_m, bf, seed);
    SlotSample s3 = bf_eval_slot_mat(r.slot_mat_ids.w, world_xz, p_mat, p_cob, warp_m, bf, seed);

    float flag_mode = saturate(r.eco_env_rules.z); // 1.0=flagstone on trail, 0.0=soil/gravel on trail + rock on steep cliffs
    float snow_f    = saturate(r.particle_col_snow.w);

    // 1) Base soil (slot 1) + secondary litter/rock (slot 3)
    float s3_mask = lerp(smoothstep(0.84f, 0.56f, bf.normal_geo.y) * (1.0f - bf.path_mask * 0.85f),
                         saturate((1.0f - bf.path_mask) * 0.86f + (1.0f - bf.sun_exposure) * 0.24f), flag_mode);
    float w_s3 = sb_height_blend(s1.height01, s3.height01, s3_mask, 0.055f);
    float3 base_alb = lerp(s1.albedo * lerp(float3(1.18f, 1.15f, 1.12f), float3(1.0f), flag_mode), s3.albedo, w_s3);
    float  base_rgh = lerp(s1.roughness, s3.roughness, w_s3);
    float  base_h01 = lerp(s1.height01, s3.height01, w_s3);
    float3 base_sg  = lerp(s1.grad_xz, s3.grad_xz, w_s3);
    float  base_ao  = lerp(s1.ao, s3.ao, w_s3);

    // 2) Primary rock/flagstone (slot 0)
    float edge_brk = bf_fbm2(world_xz * 0.92f, seed ^ 0x4488CCu);
    float edge_hi  = bf_fbm2(world_xz * 2.45f + float2(3.7f, -5.1f), seed ^ 0x918273u);
    float shoulder_w = smoothstep(0.05f, 0.78f, 1.0f - bf.path_mask);
    float cob_m = saturate(bf.path_mask * 1.24f + (edge_brk - 0.50f) * 0.82f + (edge_hi - 0.50f) * 0.36f - 0.14f);
    float cliff_m = saturate(smoothstep(0.86f, 0.62f, bf.normal_geo.y) * 1.25f + (1.0f - bf.path_mask) * smoothstep(0.42f, 0.76f, edge_brk) * 0.72f);
    float s0_mask = lerp(cliff_m, cob_m, flag_mode);
    float w_s0 = sb_height_blend(base_h01, s0.height01, s0_mask, lerp(0.032f, 0.135f, shoulder_w));
    w_s0 *= lerp(1.0f, 1.0f - shoulder_w * smoothstep(0.32f, 0.74f, edge_hi * 0.65f + (1.0f - s0.height01) * 0.35f) * 0.68f, flag_mode);

    float3 tr_alb = lerp(base_alb, s0.albedo, w_s0);
    float  tr_rgh = lerp(base_rgh, s0.roughness, w_s0);
    float  tr_h01 = lerp(base_h01, s0.height01, w_s0);
    float3 tr_sg  = lerp(base_sg,  s0.grad_xz, w_s0);
    float  tr_ao  = lerp(base_ao,  s0.ao, w_s0);

    // 3) Top-coat cover (slot 2: moss in Forest OR alpine snow strictly on N.y > cover_ny_min!)
    float stone_joint = s0.joint_mask;
    float stone_top   = s0.top_mask * w_s0;
    float cover_patch = bf_fbm2(world_xz * 0.95f + float2(5.2f, -2.9f), seed ^ 0xBEEF11u);
    float humus_brk   = smoothstep(0.32f, 0.68f, bf_fbm2(world_xz * 2.6f + float2(-3.7f, 6.4f), seed ^ 0xCAFE55u));
    float margin_b    = smoothstep(0.06f, 0.58f, 1.0f - bf.path_mask) * smoothstep(0.02f, 0.88f, bf.path_mask + 0.35f);
    float moss_m = saturate(stone_joint * w_s0 * (0.48f + 0.42f * cover_patch) * lerp(0.38f, 1.0f, humus_brk)
                          + margin_b * (0.38f + 0.42f * cover_patch) + (1.0f - bf.path_mask) * 0.34f * cover_patch);
    moss_m *= lerp(1.0f, 0.24f * smoothstep(0.45f, 0.82f, cover_patch), smoothstep(0.25f, 0.75f, stone_top));

    // Physical snow accumulation: STRICTLY N.y > terrain_cover_rules.x (0.65), NEVER on steep walls!
    float ny_snow = smoothstep(r.terrain_cover_rules.x, r.terrain_cover_rules.y, bf.normal_geo.y);
    float drift_n = bf_fbm2(world_xz * 0.34f + float2(-2.7f, 4.1f), seed ^ 0x5A0F11u);
    float drift_hi = bf_fbm2(world_xz * 1.65f + float2(4.9f, -3.3f), seed ^ 0x5A0F99u);
    float rock_peek = smoothstep(0.50f, 0.78f, bf_fbm2(world_xz * 0.68f + float2(-6.1f, 3.7f), seed ^ 0x5A77u));
    float trail_clear = smoothstep(0.14f, 0.72f, bf.path_mask + (drift_hi - 0.5f) * 0.38f) * lerp(0.50f, 0.96f, smoothstep(0.18f, 0.78f, drift_n));
    float snow_m = ny_snow * saturate(0.46f + drift_n * 0.62f + (drift_hi - 0.5f) * 0.32f + bf.cavity * 0.36f - trail_clear * 0.92f - rock_peek * 0.58f) * r.terrain_cover_rules.w;
    float cover_mask = lerp(moss_m, snow_m, snow_f);
    float w_s2 = sb_height_blend(tr_h01, s2.height01, cover_mask, lerp(0.055f, 0.085f, snow_f));

    float3 s2_alb = lerp(lerp(s3.albedo * 0.68f, s2.albedo, saturate(humus_brk * 0.78f + 0.15f)), s2.albedo, snow_f);
    float3 alb = lerp(tr_alb, s2_alb, w_s2);
    float  rgh = lerp(tr_rgh, s2.roughness, w_s2);
    float  h01 = lerp(tr_h01, s2.height01, w_s2);
    float3 sg  = lerp(tr_sg,  s2.grad_xz, w_s2);
    float  ao  = lerp(tr_ao,  s2.ao, w_s2) * lerp(1.0f - smoothstep(0.08f, 0.60f, (1.0f - s0.ao) * w_s0) * 0.25f, 1.0f, snow_f);
    float3 n_world = normalize(bf.normal_geo - sg * 0.92f);

    // 4) ContactStamp 48B physical ground deformation (snow & mud footprints via deform_stamp.slang!)
    float deform_mask = lerp((1.0f - stone_top), saturate(w_s2 + (1.0f - w_s0) * 0.75f), snow_f);
    float h_deform_m = 0.0f;
    if (stamp_count > 0u && deform_mask > 0.05f && r.eco_env_rules.w > 0.01f) {
        bridge_apply_contact_stamps(alb, rgh, ao, n_world, h_deform_m, bf.cavity, p_world,
                                    snow_f, r.eco_env_rules.w * deform_mask, wetness_g, seed, stamps, stamp_count, 1.65f);
    }

    // 5) Physical Wetness & Meltwater (damp ruts in Forest, snow-edge meltwater dampness in Alpine)
    WetnessSample ws = { alb, rgh, n_world, 0.0f, h01, ao, 0.036f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f };
    float snow_melt_edge = 4.0f * w_s2 * (1.0f - w_s2) * (1.0f - w_s0 * 0.6f);
    float rut_wet = lerp(saturate(snow_melt_edge * 0.95f + bf.cavity * bf.path_mask * 0.55f),
                         saturate(bf.cavity * 1.15f + stone_joint * w_s0 * 0.48f) * smoothstep(0.22f, 0.72f, bf.path_mask), flag_mode);
    WetnessParams wp = defaultWetnessParams();
    wp.wetness = saturate(wetness_g * rut_wet);
    wp.puddle_level = saturate(puddle_g * rut_wet * (1.0f - stone_top * 0.95f) * (1.0f - w_s2 * snow_f));
    wp.porosity = lerp(0.86f, 0.36f, stone_top); wp.slope_puddle_min = 0.88f; wp.ripple_strength = 0.08f; wp.height_span_mm = 24.0f;
    sw_apply_wetness_puddle(ws, wp, p_world, bf.normal_geo);

    // 6) Data-Driven Ecological Fertility (0.0 on solid stone tops AND 0.0 on deep snow!)
    float w1_eff = (1.0f - w_s3) * (1.0f - w_s0) * (1.0f - w_s2);
    float w3_eff = w_s3 * (1.0f - w_s0) * (1.0f - w_s2);
    float w0_eff = w_s0 * (1.0f - w_s2);
    float base_fert = w0_eff * r.slot_fertility.x + w1_eff * r.slot_fertility.y + w_s2 * r.slot_fertility.z + w3_eff * r.slot_fertility.w;
    float crev_fert = smoothstep(0.28f, 0.74f, stone_joint) * w_s0 * (r.slot_crevice_growth.z * 0.72f + r.slot_crevice_growth.y * 0.28f);
    float snow_kill = 1.0f - smoothstep(0.22f, 0.48f, w_s2) * snow_f;
    float fertility = saturate(base_fert + crev_fert * 0.98f)
                    * (1.0f - smoothstep(0.10f, 0.26f, stone_top)) * (1.0f - smoothstep(0.38f, 0.72f, ws.puddle_mask)) * snow_kill;

    SurfaceClipmapSample out_s = {
        clamp(ws.albedo * lerp(0.48f, 1.0f, ws.ao), float3(0.008f), float3(0.95f)),
        clamp(ws.roughness, 0.04f, 0.98f), normalize(ws.normal_world),
        bf.height_m + (h01 - 0.45f) * 0.044f + h_deform_m, fertility, bf.moisture, bf.sun_exposure
    };
    return out_s;
}

public SurfaceClipmapSample sample_surface_clipmap(
    Texture2D<float4> clip_tex0, Texture2D<float4> clip_tex1, SamplerState lin_samp,
    float2 world_xz, float2 origin_xz, float inv_span_m, uint seed, float sun_canopy_min = 0.16f
) {
    float2 uv = saturate((world_xz - origin_xz) * inv_span_m);
    float4 t0 = clip_tex0.SampleLevel(lin_samp, uv, 0.0f), t1 = clip_tex1.SampleLevel(lin_samp, uv, 0.0f);
    float nx = clamp(t1.g, -0.95f, 0.95f), nz = clamp(t1.b, -0.95f, 0.95f);
    SurfaceClipmapSample s = {
        float3(lod_srgb_to_linear_h(half3(t0.rgb))), max(t0.a, 0.04f),
        normalize(float3(nx, sqrt(max(1.0f - nx * nx - nz * nz, 0.04f)), nz)),
        t1.r, saturate(t1.a), eval_biome_moisture_fast(world_xz, seed), eval_biome_sun_fast(world_xz, seed, sun_canopy_min)
    };
    return s;
}

// Rule 5 (10m -> 2km): Matches mid/distant fertile ground albedo 1:1 with BiomeRecipe grass canopy
public float3 biome_eval_far_grass_match(
    float3 ground_alb, float fertility, float dist_m, float2 world_xz,
    float2 wind_dir, float wind_str, float time_s, uint seed, BiomeRecipe r, out float out_wave_lum
) {
    out_wave_lum = 1.0f;
    if (dist_m <= 10.0f || fertility <= 0.22f) return ground_alb;
    float far_w = smoothstep(10.0f, 36.0f, dist_m) * smoothstep(0.22f, 0.64f, fertility);
    float patch_v = bf_vnoise2(world_xz * 0.065f + float2(3.1f, -2.7f), seed ^ 0x4F2A11u);
    float micro_v = bf_vnoise2(world_xz * 0.42f + float2(-5.2f, 1.9f), seed ^ 0x9B3C77u);
    float3 grass_avg = lerp(r.grass_root_col_dens.rgb * 1.15f, r.grass_far_col_hmax.rgb * 1.25f, patch_v)
                     * (0.78f + 0.44f * micro_v);
    float wave = sin(dot(world_xz, wind_dir) * 0.24f + time_s * 1.45f) * 0.5f + 0.5f;
    float wave2 = sin(dot(world_xz, float2(-wind_dir.y, wind_dir.x)) * 0.14f + time_s * 0.9f) * 0.5f + 0.5f;
    out_wave_lum = lerp(1.0f, 0.88f + 0.24f * (wave * 0.7f + wave2 * 0.3f) * saturate(wind_str * 4.0f), far_w);
    return lerp(ground_alb, grass_avg * out_wave_lum, far_w * 0.94f);
}

[shader("compute")] [numthreads(8, 8, 1)]
public void cs_bake_surface_clipmap(
    uint3 tid : SV_DispatchThreadID,
    ConstantBuffer<ClipmapBakeParams> p,
    ConstantBuffer<BiomeRecipe> recipe,
    StructuredBuffer<BiomeContactStamp> contact_stamps,
    RWTexture2D<float4> out_tex0, RWTexture2D<float4> out_tex1
) {
    if (tid.x >= p.tex_size || tid.y >= p.tex_size) return;
    float2 world_xz = p.origin_xz + ((float2(tid.xy) + 0.5f) / float(p.tex_size)) * p.span_m;
    SurfaceClipmapSample s = eval_biome_surface(world_xz, p.seed, p.wetness, p.puddle_level, recipe, contact_stamps, p.stamp_count);
    out_tex0[tid.xy] = float4(lod_linear_to_srgb(s.albedo), s.roughness);
    out_tex1[tid.xy] = float4(s.height, s.normal.x, s.normal.z, s.fertility);
}
