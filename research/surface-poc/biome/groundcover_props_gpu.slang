// Bob Procedural Biome Generation — Layer 3 (Onda 4): 100% Data-Driven 8-Species Props + ContactStamp 48B
// All 8 species weights/scales/top-coats driven strictly by BiomeRecipe (256B): zero hardcoded biome branches.
// Targets: Metal MSL (macOS), Vulkan SPIR-V, D3D12 HLSL SM 6.0 (Windows). MIT/Apache-2.0.

module groundcover_props_gpu;

import biome_field;
import biome_recipe;
import biome_props_shading;
import grass_gpu;
import ground_interaction;
import surface_lod;

public static const uint GP_NUM_ARCHETYPES = 8u;
public static const uint GP_NUM_LODS       = 3u;
public static const uint GP_NUM_BUCKETS    = 24u;

public struct PropVertex {
    public float4 pos_wind;   // xyz = local pos (m), w = wind_weight
    public float4 norm_ao;    // xyz = local normal,  w = self AO
    public float4 part_uv;    // x = part_id, y = u, z = v, w = sss_mask
};

public struct PropMeshRange {
    public uint indexCount, indexStart;
    public int  baseVertex;
    public uint archetype;
};

public struct DrawIndexedIndirectArgs {
    public uint indexCount, instanceCount, indexStart;
    public int  baseVertex;
    public uint baseInstance;
};

public struct PropInstance {
    public float4 pos_scale;      // xyz = world pos (embedded), w = uniform scale
    public float4 gnorm_yaw;      // xyz = aligned up normal, w = yaw radians
    public float4 root_alb_tint;  // rgb = ground clipmap albedo, w = per-instance tint [0..1]
    public float4 arch_var_wet;   // x = arch (+16 if near_player_physics), y = moist, z = sun, w = rnd
};

public struct PropScatterConfig {
    public float4 grid_origin_cell; // xy = origin_xz, z = cell_m, w = max_dist_m
    public uint4  prop_cfg;         // x = grid_w, y = grid_h, z = max_per_bucket, w = seed
    public float4 dist_range;       // x = min_dist_m, y = is_far_cascade (0/1), z = pad, w = pad
};

static uint gp_pcg(uint v) {
    uint s = v * 747796405u + 2891336453u;
    uint w = ((s >> ((s >> 28u) + 4u)) ^ s) * 277803737u;
    return (w >> 22u) ^ w;
}

static float2 gp_hash22(int2 p, uint seed) {
    uint h1 = gp_pcg(asuint(p.x) ^ gp_pcg(asuint(p.y) ^ (seed * 0x9E3779B9u)));
    return float2(h1 & 0x00FFFFFFu, gp_pcg(h1 ^ 0x85EBCA6Bu) & 0x00FFFFFFu) * (1.0f / 16777216.0f);
}

static float gp_hash21(int2 p, uint seed) {
    return float(gp_pcg(asuint(p.x) ^ gp_pcg(asuint(p.y) ^ (seed * 0xC2B2AE35u))) & 0x00FFFFFFu) * (1.0f / 16777216.0f);
}

static float gp_sample_shadow_pcf(Texture2D<float> smap, SamplerState ssamp, float4 lclip, float bias) {
    float3 p = lclip.xyz / max(lclip.w, 1e-5f);
    float2 uv = float2(p.x * 0.5f + 0.5f, 0.5f - p.y * 0.5f);
    if (uv.x < 0.01f || uv.x > 0.99f || uv.y < 0.01f || uv.y > 0.99f || p.z <= 0.0f || p.z >= 1.0f) return 1.0f;
    float t = 1.0f / 2048.0f, z = p.z - bias;
    float vis = ((z <= smap.SampleLevel(ssamp, uv, 0.0f)) ? 1.0f : 0.0f)
              + ((z <= smap.SampleLevel(ssamp, uv + float2( t,  t), 0.0f)) ? 1.0f : 0.0f)
              + ((z <= smap.SampleLevel(ssamp, uv + float2(-t,  t), 0.0f)) ? 1.0f : 0.0f)
              + ((z <= smap.SampleLevel(ssamp, uv + float2( t, -t), 0.0f)) ? 1.0f : 0.0f)
              + ((z <= smap.SampleLevel(ssamp, uv + float2(-t, -t), 0.0f)) ? 1.0f : 0.0f);
    return vis * 0.2f;
}

[shader("compute")] [numthreads(24, 1, 1)]
public void cs_clear_props_indirect(uint3 tid : SV_DispatchThreadID, StructuredBuffer<PropMeshRange> ranges, RWStructuredBuffer<DrawIndexedIndirectArgs> io_args) {
    if (tid.x >= GP_NUM_BUCKETS) return;
    PropMeshRange r = ranges[tid.x];
    DrawIndexedIndirectArgs a = { r.indexCount, 0u, r.indexStart, r.baseVertex, 0u };
    io_args[tid.x] = a;
}

static bool gp_try_emit(
    uint arch, float2 world_xz, float footprint_r, float embed_m, float align_w,
    float scale_m, float yaw, float tint, float rnd_v, bool bypass_moist,
    GrassFrameUniforms u, PropScatterConfig pc, BiomeRecipe recipe,
    Texture2D<float4> clip_tex0, Texture2D<float4> clip_tex1,
    Texture2D<float4> far_tex0,  Texture2D<float4> far_tex1, SamplerState lin_samp,
    RWStructuredBuffer<PropInstance> out_instances, RWStructuredBuffer<DrawIndexedIndirectArgs> io_args
) {
    float2 uv_c = (world_xz - u.clip_origin_span.xy) * u.clip_origin_span.w;
    float2 uv_f = (world_xz - u.far_origin_span.xy)  * u.far_origin_span.w;
    if (uv_f.x < 0.02f || uv_f.x > 0.98f || uv_f.y < 0.02f || uv_f.y > 0.98f) return false;

    bool in_clip = (uv_c.x > 0.02f && uv_c.x < 0.98f && uv_c.y > 0.02f && uv_c.y < 0.98f);
    float f_min = 0.0f, pos_y = 0.0f;
    SurfaceClipmapSample surf;
    if (in_clip) {
        float duv = footprint_r * u.clip_origin_span.w;
        float4 c0  = clip_tex1.SampleLevel(lin_samp, uv_c, 0.0f);
        float4 cx1 = clip_tex1.SampleLevel(lin_samp, saturate(uv_c + float2(duv, 0.0f)), 0.0f);
        float4 cx0 = clip_tex1.SampleLevel(lin_samp, saturate(uv_c - float2(duv, 0.0f)), 0.0f);
        float4 cz1 = clip_tex1.SampleLevel(lin_samp, saturate(uv_c + float2(0.0f, duv)), 0.0f);
        float4 cz0 = clip_tex1.SampleLevel(lin_samp, saturate(uv_c - float2(0.0f, duv)), 0.0f);
        f_min = min(c0.a, min(min(cx1.a, cx0.a), min(cz1.a, cz0.a)));
        float h_min = min(c0.r, min(min(cx1.r, cx0.r), min(cz1.r, cz0.r)));
        float sink_w = (arch >= 4u) ? 0.85f : 0.55f;
        pos_y = lerp(c0.r, h_min, sink_w) - embed_m;
        surf = sample_surface_clipmap(clip_tex0, clip_tex1, lin_samp, world_xz, u.clip_origin_span.xy, u.clip_origin_span.w, pc.prop_cfg.w, recipe.eco_env_rules.y);
    } else {
        float4 c0 = far_tex1.SampleLevel(lin_samp, uv_f, 0.0f);
        f_min = c0.a;
        pos_y = c0.r - embed_m;
        surf = sample_surface_clipmap(far_tex0, far_tex1, lin_samp, world_xz, u.far_origin_span.xy, u.far_origin_span.w, pc.prop_cfg.w, recipe.eco_env_rules.y);
    }

    float snow_f = saturate(recipe.particle_col_snow.w);
    float min_fert = (arch == 0u) ? 0.40f : ((arch >= 4u) ? lerp(0.28f, 0.00f, snow_f) : 0.34f);
    if (f_min < min_fert) return false;

    float3 world_pos = float3(world_xz.x, pos_y, world_xz.y);
    float dist = length(world_pos - u.camera_pos_exp.xyz);
    float min_d = max(pc.dist_range.x, (arch == 0u) ? 1.25f : 0.35f);
    if (dist < min_d || dist > pc.grid_origin_cell.w) return false;
    float pad = (arch == 6u) ? 1.45f : ((arch == 0u || arch == 7u) ? 0.95f : 0.45f);
    for (int p = 0; p < 4; ++p)
        if (dot(u.frustum_planes[p].xyz, world_pos) + u.frustum_planes[p].w < -pad) return false;

    uint seed = pc.prop_cfg.w;
    float cx_trail = biome_trail_center_x(world_xz.y);
    float path_dist = abs(world_xz.x - cx_trail);
    float on_trail = eval_biome_path_fast(world_xz, seed);
    float rut_cavity = smoothstep(0.55f, 1.05f, path_dist) * (1.0f - smoothstep(1.05f, 2.60f, path_dist));
    float moist_eff = saturate(surf.moisture + rut_cavity * 0.34f + (1.0f - surf.sun_exposure) * 0.18f);

    if (arch == 0u) { if (path_dist < 0.86f || moist_eff < 0.44f || on_trail > 0.32f) return false; }
    else if (arch == 1u) { if (path_dist < 0.56f || path_dist > 5.5f || on_trail > 0.54f || moist_eff < 0.36f) return false; }
    else if (arch == 2u) { if (path_dist < 0.65f || path_dist > 5.8f || on_trail > 0.44f || (!bypass_moist && moist_eff < 0.58f)) return false; }
    else if (arch == 3u) { if (path_dist < 0.72f || path_dist > 4.2f || on_trail > 0.40f || surf.sun_exposure < 0.55f) return false; }
    else if (arch == 4u) { if (path_dist < 0.62f || path_dist > 2.6f || on_trail > 0.54f) return false; }
    else if (arch == 5u) { if (path_dist < 0.54f || path_dist > 2.8f || on_trail > 0.68f) return false; }
    else if (arch == 6u) {
        if (path_dist < 1.38f || path_dist > 13.5f || on_trail > 0.08f) return false;
        float2 ax = float2(cos(yaw), sin(yaw)) * (0.86f * scale_m);
        float2 e0 = world_xz - ax, e1 = world_xz + ax;
        if (abs(e0.x - biome_trail_center_x(e0.y)) < 1.28f || abs(e1.x - biome_trail_center_x(e1.y)) < 1.28f) return false;
        if (eval_biome_path_fast(e0, seed) > 0.10f || eval_biome_path_fast(e1, seed) > 0.10f) return false;
    } else {
        if (path_dist < 1.22f || path_dist > 18.0f || on_trail > 0.14f) return false;
    }

    uint lod = (dist < 7.0f) ? 0u : ((dist < 22.0f) ? 1u : 2u);
    uint bucket = arch * GP_NUM_LODS + lod;
    uint slot = 0u;
    InterlockedAdd(io_args[bucket].instanceCount, 1u, slot);
    if (slot >= pc.prop_cfg.z) return false;

    bool near_phys = ((arch == 4u || arch == 5u) && length(world_pos - u.player_pos_imp.xyz) < 1.5f);
    float arch_packed = float(arch + (near_phys ? 16u : 0u));

    float3 up_n = normalize(lerp(float3(0.0f, 1.0f, 0.0f), surf.normal, align_w));
    PropInstance inst = {
        float4(world_pos, scale_m),
        float4(up_n, yaw),
        float4(surf.albedo, tint),
        float4(arch_packed, surf.moisture, surf.sun_exposure, rnd_v)
    };
    out_instances[bucket * pc.prop_cfg.z + slot] = inst;
    return true;
}

// Compute shader 2: World-space anchored 8-species ecological scatter driven 100% by BiomeRecipe
[shader("compute")] [numthreads(8, 8, 1)]
public void cs_scatter_props(
    uint3 tid : SV_DispatchThreadID,
    ConstantBuffer<GrassFrameUniforms> u,
    ConstantBuffer<PropScatterConfig> pc,
    ConstantBuffer<BiomeRecipe> recipe,
    Texture2D<float4> clip_tex0, Texture2D<float4> clip_tex1,
    Texture2D<float4> far_tex0,  Texture2D<float4> far_tex1, SamplerState lin_samp,
    RWStructuredBuffer<PropInstance> out_instances,
    RWStructuredBuffer<DrawIndexedIndirectArgs> io_args
) {
    if (tid.x >= pc.prop_cfg.x || tid.y >= pc.prop_cfg.y) return;
    uint seed = pc.prop_cfg.w;
    float cell = pc.grid_origin_cell.z;
    float2 base_xz = pc.grid_origin_cell.xy;
    bool is_far = (pc.dist_range.y > 0.5f);

    // 0. Ferns: world-anchored stride 5
    float w0 = recipe_prop_weight(recipe, 0u);
    if (w0 > 0.001f && (tid.x % 5u) == 0u && (tid.y % 5u) == 0u) {
        float cs = cell * 5.0f;
        int2 wc = int2(floor(base_xz / cs)) + int2(int(tid.x / 5u), int(tid.y / 5u));
        float2 wxz = (float2(wc) + lerp(float2(0.18f), float2(0.82f), gp_hash22(wc, seed ^ 0x11223344u))) * cs;
        float p = gp_hash21(wc, seed ^ 0x55667788u);
        if (p < (is_far ? 0.45f : 0.62f) * w0) {
            float2 r2 = gp_hash22(wc, seed ^ 0x99AABBCCu);
            float sc = lerp(0.58f, 1.08f, r2.x) * (is_far ? 1.25f : 1.0f) * recipe_prop_scale(recipe, 0u);
            gp_try_emit(0u, wxz, 0.22f * sc, 0.028f, 0.25f, sc, r2.y * GG_TAU, p, r2.x, false, u, pc, recipe, clip_tex0, clip_tex1, far_tex0, far_tex1, lin_samp, out_instances, io_args);
        }
    }

    // 1. Clover: world-anchored stride 3
    float w1 = recipe_prop_weight(recipe, 1u);
    if (w1 > 0.001f && (tid.x % 3u) == 1u && (tid.y % 3u) == 1u) {
        float cs = cell * 3.0f;
        int2 wc = int2(floor(base_xz / cs)) + int2(int(tid.x / 3u), int(tid.y / 3u));
        float2 wxz = (float2(wc) + lerp(float2(0.08f), float2(0.92f), gp_hash22(wc, seed ^ 0x22334455u))) * cs;
        float cl_patch = bf_fbm2(wxz * 0.85f + float2(-1.7f, 3.4f), seed ^ 0xC10FE8u);
        float p = gp_hash21(wc, seed ^ 0x66778899u);
        if (cl_patch > 0.42f && p < (is_far ? 0.48f : 0.86f) * w1) {
            float2 r2 = gp_hash22(wc, seed ^ 0xAABBCCDDu);
            float sc = lerp(0.90f, 1.50f, r2.x) * (is_far ? 1.35f : 1.0f) * recipe_prop_scale(recipe, 1u);
            gp_try_emit(1u, wxz, 0.14f * sc, 0.012f, 0.65f, sc, r2.y * GG_TAU, p, r2.x, false, u, pc, recipe, clip_tex0, clip_tex1, far_tex0, far_tex1, lin_samp, out_instances, io_args);
        }
    }

    // 6. Fallen Logs (PROP_FALLEN_LOG): world-anchored stride 12 + ecological mushrooms (if enabled in recipe)
    float w6 = recipe_prop_weight(recipe, 6u);
    if (w6 > 0.001f && (tid.x % 12u) == 4u && (tid.y % 12u) == 6u) {
        float cs = cell * 12.0f;
        int2 wc = int2(floor(base_xz / cs)) + int2(int(tid.x / 12u), int(tid.y / 12u));
        float2 wxz = (float2(wc) + lerp(float2(0.18f), float2(0.82f), gp_hash22(wc, seed ^ 0x71061234u))) * cs;
        float p = gp_hash21(wc, seed ^ 0x71065678u);
        if (p < (is_far ? 0.36f : 0.56f) * w6) {
            float2 r2 = gp_hash22(wc, seed ^ 0x71069ABCu);
            float sc = lerp(0.62f, 1.38f, r2.x) * recipe_prop_scale(recipe, 6u);
            float yaw = r2.y * GG_TAU;
            if (gp_try_emit(6u, wxz, 0.32f * sc, 0.036f, 0.88f, sc, yaw, p, r2.x, false, u, pc, recipe, clip_tex0, clip_tex1, far_tex0, far_tex1, lin_samp, out_instances, io_args) && !is_far && recipe_prop_weight(recipe, 2u) > 0.01f) {
                float2 ax = float2(cos(yaw), sin(yaw)), perp = float2(-ax.y, ax.x);
                for (int m = 0; m < 3; ++m) {
                    float2 rm = gp_hash22(wc + int2(m * 19, m * 37), seed ^ 0x4D557106u);
                    float along = lerp(-0.52f, 0.52f, rm.x) * sc, side_s = (m == 1) ? -1.0f : 1.0f;
                    float2 mxz = wxz + ax * along + perp * (side_s * (0.14f + 0.10f * rm.y) * sc);
                    float msc = lerp(0.95f, 1.55f, rm.y) * recipe_prop_scale(recipe, 2u);
                    gp_try_emit(2u, mxz, 0.06f * msc, 0.010f, 0.22f, msc, rm.x * GG_TAU, rm.y, rm.x, true, u, pc, recipe, clip_tex0, clip_tex1, far_tex0, far_tex1, lin_samp, out_instances, io_args);
                }
            }
        }
    }

    // 7. Geological Cleaved Boulders (PROP_BOULDER): world-anchored stride 9 + companion flowers
    float w7 = recipe_prop_weight(recipe, 7u);
    if (w7 > 0.001f && (tid.x % 9u) == 7u && (tid.y % 9u) == 3u) {
        float cs = cell * 9.0f;
        int2 wc = int2(floor(base_xz / cs)) + int2(int(tid.x / 9u), int(tid.y / 9u));
        float2 wxz = (float2(wc) + lerp(float2(0.15f), float2(0.85f), gp_hash22(wc, seed ^ 0x8B011234u))) * cs;
        float p = gp_hash21(wc, seed ^ 0x8B015678u);
        if (p < min((is_far ? 0.34f : 0.48f) * w7, 0.92f)) {
            float2 r2 = gp_hash22(wc, seed ^ 0x8B019ABCu);
            float sc = lerp(0.58f, 1.46f, r2.x) * recipe_prop_scale(recipe, 7u);
            if (gp_try_emit(7u, wxz, 0.28f * sc, 0.044f, 0.68f, sc, r2.y * GG_TAU, p, r2.x, false, u, pc, recipe, clip_tex0, clip_tex1, far_tex0, far_tex1, lin_samp, out_instances, io_args) && !is_far && recipe_prop_weight(recipe, 3u) > 0.01f) {
                for (int c = 0; c < 2; ++c) {
                    float2 rc = gp_hash22(wc + int2(c * 31, c * 17), seed ^ 0x8B01F10Au);
                    if (rc.x > recipe_prop_weight(recipe, 3u)) continue;
                    float ang = rc.x * GG_TAU, rad = lerp(0.32f, 0.56f, rc.y) * sc;
                    float fsc = lerp(0.90f, 1.35f, rc.x) * recipe_prop_scale(recipe, 3u);
                    gp_try_emit(3u, wxz + float2(cos(ang), sin(ang)) * rad, 0.07f * fsc, 0.010f, 0.25f, fsc, rc.y * GG_TAU, rc.x, rc.y, false, u, pc, recipe, clip_tex0, clip_tex1, far_tex0, far_tex1, lin_samp, out_instances, io_args);
                }
            }
        }
    }

    if (is_far) return;

    // 2. Damp-Zone Mushrooms: world-anchored stride 4
    float w2 = recipe_prop_weight(recipe, 2u);
    if (w2 > 0.001f && (tid.x % 4u) == 2u && (tid.y % 4u) == 0u) {
        float cs = cell * 4.0f;
        int2 wc = int2(floor(base_xz / cs)) + int2(int(tid.x / 4u), int(tid.y / 4u));
        float2 wxz = (float2(wc) + lerp(float2(0.15f), float2(0.85f), gp_hash22(wc, seed ^ 0x33445566u))) * cs;
        float p = gp_hash21(wc, seed ^ 0x778899AAu);
        if (p < 0.48f * w2) {
            float2 r2 = gp_hash22(wc, seed ^ 0xBBCCDDEEu);
            float sc = lerp(1.00f, 1.58f, r2.x) * recipe_prop_scale(recipe, 2u);
            gp_try_emit(2u, wxz, 0.07f * sc, 0.010f, 0.22f, sc, r2.y * GG_TAU, p, r2.x, false, u, pc, recipe, clip_tex0, clip_tex1, far_tex0, far_tex1, lin_samp, out_instances, io_args);
        }
    }

    // 3. Sunlit Wildflowers: 3-bloom clusters
    float w3 = recipe_prop_weight(recipe, 3u);
    if (w3 > 0.001f && (tid.x % 6u) == 3u && (tid.y % 6u) == 2u) {
        float cs = cell * 6.0f;
        int2 wc = int2(floor(base_xz / cs)) + int2(int(tid.x / 6u), int(tid.y / 6u));
        float2 wxz = (float2(wc) + lerp(float2(0.16f), float2(0.84f), gp_hash22(wc, seed ^ 0x44556677u))) * cs;
        float p = gp_hash21(wc, seed ^ 0x8899AABBu);
        if (p < 0.36f * w3) {
            for (int c = 0; c < 3; ++c) {
                float2 rc = gp_hash22(wc + int2(c * 23, c * 41), seed ^ 0xCCDDEEFFu);
                float ang = rc.x * GG_TAU, rad = (c == 0) ? 0.0f : lerp(0.10f, 0.24f, rc.y);
                float sc = lerp(0.82f, 1.32f, rc.x) * recipe_prop_scale(recipe, 3u);
                gp_try_emit(3u, wxz + float2(cos(ang), sin(ang)) * rad, 0.07f * sc, 0.010f, 0.25f, sc, rc.y * GG_TAU, p, rc.x, false, u, pc, recipe, clip_tex0, clip_tex1, far_tex0, far_tex1, lin_samp, out_instances, io_args);
            }
        }
    }

    // 4. Fallen Twigs: world-anchored stride 5
    float w4 = recipe_prop_weight(recipe, 4u);
    if (w4 > 0.001f && (tid.x % 5u) == 0u && (tid.y % 5u) == 3u) {
        float cs = cell * 5.0f;
        int2 wc = int2(floor(base_xz / cs)) + int2(int(tid.x / 5u), int(tid.y / 5u));
        float2 wxz = (float2(wc) + lerp(float2(0.10f), float2(0.90f), gp_hash22(wc, seed ^ 0x55667799u))) * cs;
        float p = gp_hash21(wc, seed ^ 0x99AABBDDu);
        if (p < min(0.56f * w4, 0.92f)) {
            float2 r2 = gp_hash22(wc, seed ^ 0xDDEEFF11u);
            float sc = lerp(0.90f, 1.75f, r2.x) * recipe_prop_scale(recipe, 4u);
            gp_try_emit(4u, wxz, 0.15f * sc, 0.012f, 0.85f, sc, r2.y * GG_TAU, p, r2.x, false, u, pc, recipe, clip_tex0, clip_tex1, far_tex0, far_tex1, lin_samp, out_instances, io_args);
        }
    }

    // 5. Loose Pebbles: world-anchored stride 3
    float w5 = recipe_prop_weight(recipe, 5u);
    if (w5 > 0.001f && (tid.x % 3u) == 2u && (tid.y % 3u) == 2u) {
        float cs = cell * 3.0f;
        int2 wc = int2(floor(base_xz / cs)) + int2(int(tid.x / 3u), int(tid.y / 3u));
        float2 wxz = (float2(wc) + lerp(float2(0.15f), float2(0.85f), gp_hash22(wc, seed ^ 0x667788AAu))) * cs;
        float p = gp_hash21(wc, seed ^ 0xAABBCCEEu);
        if (p < min(0.48f * w5, 0.92f)) {
            float2 r2 = gp_hash22(wc, seed ^ 0xEEFF1122u);
            float sc = lerp(0.65f, 1.45f, r2.x) * recipe_prop_scale(recipe, 5u);
            gp_try_emit(5u, wxz, 0.08f * sc, 0.012f, 0.82f, sc, r2.y * GG_TAU, p, r2.x, false, u, pc, recipe, clip_tex0, clip_tex1, far_tex0, far_tex1, lin_samp, out_instances, io_args);
        }
    }
}

static void gp_eval_vertex(
    PropVertex v, PropInstance inst, GrassFrameUniforms u,
    StructuredBuffer<BiomeContactStamp> stamps,
    out float3 out_wp, out float3 out_n
) {
    float3 up_v = normalize(inst.gnorm_yaw.xyz);
    float yaw = inst.gnorm_yaw.w;
    float3 fwd_raw = float3(cos(yaw), 0.0f, sin(yaw));
    float3 rgt = normalize(cross(up_v, fwd_raw));
    float3 fwd = cross(rgt, up_v);

    float sc = inst.pos_scale.w;
    float3 lp = v.pos_wind.xyz * sc;
    float3 wp_local = rgt * lp.x + up_v * lp.y + fwd * lp.z;

    float w_wt = v.pos_wind.w;
    if (w_wt > 0.001f) {
        float time = u.camera_fwd_time.w;
        float2 wdir = normalize(u.wind_fog_cfg.xy + float2(1e-4f, 0.0f));
        float phase = dot(inst.pos_scale.xz, wdir) * 0.85f + time * 1.45f + inst.arch_var_wet.w * 6.28f;
        float sway = (sin(phase) * 0.65f + 0.35f + sin(time * 3.8f + lp.x * 8.0f + lp.z * 7.0f) * 0.22f)
                   * u.wind_fog_cfg.z * w_wt * sc * 0.14f;
        wp_local += float3(wdir.x * sway, -abs(sway) * 0.22f, wdir.y * sway);

        uint stamp_cnt = uint(u.player_pos_imp.w + 0.5f);
        if (stamp_cnt > 0u) {
            uint arch = uint(inst.arch_var_wet.x + 0.5f) & 15u;
            float stiff = (arch == 0u) ? 1.15f : 0.82f;
            wp_local += gi_eval_foliage_bend(inst.pos_scale.xyz, stiff, stamps, stamp_cnt) * (w_wt * sc * 0.42f);
        }
    }

    out_wp = inst.pos_scale.xyz + wp_local;
    out_n  = normalize(rgt * v.norm_ao.x + up_v * v.norm_ao.y + fwd * v.norm_ao.z);
}

public struct PropVSOut {
    public float4 clip_pos    : SV_Position;
    public float3 world_pos   : TEXCOORD0;
    public float3 normal_w    : TEXCOORD1;
    public float3 root_albedo : TEXCOORD2;
    public float4 part_uv     : TEXCOORD3;
    public float4 light_clip  : TEXCOORD4;
    public float4 meta        : TEXCOORD5;
};

[shader("vertex")]
public float4 vs_prop_shadow(uint vid : SV_VertexID, uint iid : SV_InstanceID, ConstantBuffer<GrassFrameUniforms> u, ConstantBuffer<PropScatterConfig> pc,
                             StructuredBuffer<PropVertex> prop_verts, StructuredBuffer<PropInstance> prop_instances, StructuredBuffer<BiomeContactStamp> stamps, uniform uint bucket_id) : SV_Position {
    float3 wp, wn;
    gp_eval_vertex(prop_verts[vid], prop_instances[bucket_id * pc.prop_cfg.z + iid], u, stamps, wp, wn);
    return mul(u.light_view_proj, float4(wp, 1.0f));
}

[shader("vertex")]
public PropVSOut vs_prop(uint vid : SV_VertexID, uint iid : SV_InstanceID, ConstantBuffer<GrassFrameUniforms> u, ConstantBuffer<PropScatterConfig> pc,
                         StructuredBuffer<PropVertex> prop_verts, StructuredBuffer<PropInstance> prop_instances, StructuredBuffer<BiomeContactStamp> stamps, uniform uint bucket_id) {
    PropVertex v = prop_verts[vid]; PropInstance inst = prop_instances[bucket_id * pc.prop_cfg.z + iid];
    float3 wp, wn; gp_eval_vertex(v, inst, u, stamps, wp, wn);
    PropVSOut o = { mul(u.view_proj, float4(wp, 1.0f)), wp, wn, inst.root_alb_tint.rgb,
                    v.part_uv, mul(u.light_view_proj, float4(wp, 1.0f)),
                    float4(inst.arch_var_wet.x, v.norm_ao.w, inst.root_alb_tint.w, saturate(v.pos_wind.y * 3.0f)) };
    return o;
}

[shader("fragment")]
public float4 fs_prop(
    PropVSOut inp,
    ConstantBuffer<GrassFrameUniforms> u,
    ConstantBuffer<BiomeRecipe> recipe,
    Texture2D<float> shd_tex, SamplerState shd_samp,
    Texture2D<float4> bark_t0, Texture2D<float4> bark_t1,
    Texture2D<float4> gran_t0, Texture2D<float4> gran_t1,
    Texture2D<float4> top_t0,  Texture2D<float4> top_t1,
    SamplerState rep_samp
) : SV_Target0 {
    uint arch = uint(inp.meta.x + 0.5f) & 15u;
    float dist = length(u.camera_pos_exp.xyz - inp.world_pos);
    float d_start = (arch <= 1u || arch >= 6u) ? 68.0f : 22.0f;
    float d_end   = (arch <= 1u || arch >= 6u) ? 100.0f : 30.0f;
    float fade = 1.0f - smoothstep(d_start, d_end, dist);
    if (fade < 0.999f && fade <= gi_blue_noise(inp.clip_pos.xy)) discard;

    float3 N_geo = normalize(inp.normal_w);
    float3 V = normalize(u.camera_pos_exp.xyz - inp.world_pos);
    float3 L = normalize(u.light_dir_sun.xyz);
    if (arch < 4u && dot(N_geo, V) < 0.0f) N_geo = -N_geo;

    PropShadeResult sr = eval_prop_surface(arch, inp.world_pos, N_geo, V, inp.root_albedo,
                                           inp.part_uv, inp.meta.z, inp.meta.w, u.grid_cfg.w, recipe,
                                           bark_t0, bark_t1, gran_t0, gran_t1, top_t0, top_t1, rep_samp);
    float3 N = sr.normal_w, H = normalize(V + L);
    float ao = saturate(inp.meta.y * sr.ao_mult);

    float shd = lerp(0.28f, 1.0f, gp_sample_shadow_pcf(shd_tex, shd_samp, inp.light_clip, 0.0012f));
    float dapple = eval_biome_sun_fast(inp.world_pos.xz, u.grid_cfg.w, recipe.eco_env_rules.y);
    float NdotL = saturate(dot(N, L) * 0.82f + 0.18f), NdotV = max(dot(N, V), 0.06f);
    float3 spec = float3(lod_ggx_specular_h(half(saturate(dot(N, H))), half(NdotV), half(NdotL), half(saturate(dot(V, H))), half(sr.roughness), half3(0.032h)));
    float sss_v = pow(saturate(dot(V, -(L + N * 0.28f))), 3.4f) * 0.82f + 0.18f;
    float3 direct = (sr.albedo * (NdotL / GG_PI) + spec * saturate(dot(N, L)) * 0.50f + sr.sss_col * sss_v)
                  * (u.light_col_amb.rgb * (u.light_dir_sun.w * dapple * shd)) * ao;
    float3 sheen = sr.sheen_col * (dapple * shd * ao);

    float3 env_d = lerp(float3(0.10f, 0.12f, 0.15f), float3(0.22f, 0.36f, 0.58f), saturate(N.y * 0.5f + 0.5f));
    half3 rad = half3(direct + sheen + sr.albedo * env_d * (u.light_col_amb.w * ao));

    half fog_t = half(1.0f - exp(-max(dist - 12.0f, 0.0f) * u.wind_fog_cfg.w));
    half3 fog_col = recipe_eval_fog_color(recipe, half3(V), half3(L));
    return float4(float3(lod_agx_h(lerp(rad, fog_col * half(u.light_dir_sun.w * 0.13f), fog_t) * half(u.camera_pos_exp.w))), 1.0f);
}
