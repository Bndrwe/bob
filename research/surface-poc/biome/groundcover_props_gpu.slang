// Bob Procedural Biome Generation — Layer 3: GPU 3D Procedural Groundcover Props
// 6 procedural archetypes (Fern, Clover, Mushroom, Wildflower, Twig, Pebble) x 3 LODs
// + Poisson-jittered compute scatter + BiomeField coupling + Vertex Wind + Unified Shadow Map.
// Targets: Metal MSL (macOS), Vulkan SPIR-V, D3D12 HLSL SM 6.0 (Windows). MIT/Apache-2.0.

module groundcover_props_gpu;

import biome_field;
import grass_gpu;
import surface_lod;

public static const uint GP_NUM_ARCHETYPES = 6u;
public static const uint GP_NUM_LODS       = 3u;
public static const uint GP_NUM_BUCKETS    = 18u;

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
    public float4 arch_var_wet;   // x = archetype id, y = moisture, z = sun_exposure, w = seed_rand
};

public struct PropScatterConfig {
    public float4 grid_origin_cell; // xy = origin_xz, z = cell_m (0.125m), w = max_dist_m
    public uint4  prop_cfg;         // x = grid_w (128), y = grid_h (128), z = max_per_bucket, w = seed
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
    float vis = 0.0f;
    for (int y = -1; y <= 1; ++y)
        for (int x = -1; x <= 1; ++x)
            vis += (p.z - bias <= smap.SampleLevel(ssamp, uv + float2(float(x), float(y)) * (1.0f / 2048.0f), 0.0f)) ? 1.0f : 0.0f;
    return vis * (1.0f / 9.0f);
}

// Compute shader 1: reset indirect instance counts from startup PropMeshRange table
[shader("compute")] [numthreads(18, 1, 1)]
public void cs_clear_props_indirect(
    uint3 tid : SV_DispatchThreadID,
    StructuredBuffer<PropMeshRange> ranges,
    RWStructuredBuffer<DrawIndexedIndirectArgs> io_args
) {
    if (tid.x >= GP_NUM_BUCKETS) return;
    PropMeshRange r = ranges[tid.x];
    DrawIndexedIndirectArgs a = { r.indexCount, 0u, r.indexStart, r.baseVertex, 0u };
    io_args[tid.x] = a;
}

static void gp_try_emit(
    uint arch, float2 world_xz, float footprint_r, float embed_m, float align_w,
    float scale_m, float yaw, float tint, float rnd_v,
    GrassFrameUniforms u, PropScatterConfig pc,
    Texture2D<float4> clip_tex0, Texture2D<float4> clip_tex1, SamplerState lin_samp,
    RWStructuredBuffer<PropInstance> out_instances, RWStructuredBuffer<DrawIndexedIndirectArgs> io_args
) {
    float2 uv = (world_xz - u.clip_origin_span.xy) * u.clip_origin_span.w;
    if (uv.x < 0.02f || uv.x > 0.98f || uv.y < 0.02f || uv.y > 0.98f) return;

    // 5-tap footprint height + fertility check: ZERO floating on slopes, ZERO piercing stone tops!
    float duv = footprint_r * u.clip_origin_span.w;
    float4 c0 = clip_tex1.SampleLevel(lin_samp, uv, 0.0f);
    float4 cx1 = clip_tex1.SampleLevel(lin_samp, uv + float2(duv, 0.0f), 0.0f);
    float4 cx0 = clip_tex1.SampleLevel(lin_samp, uv - float2(duv, 0.0f), 0.0f);
    float4 cz1 = clip_tex1.SampleLevel(lin_samp, uv + float2(0.0f, duv), 0.0f);
    float4 cz0 = clip_tex1.SampleLevel(lin_samp, uv - float2(0.0f, duv), 0.0f);

    float f_min = min(c0.a, min(min(cx1.a, cx0.a), min(cz1.a, cz0.a)));
    float min_fert = (arch == 0u) ? 0.40f : ((arch == 4u || arch == 5u) ? 0.28f : 0.36f);
    if (f_min < min_fert) return;

    float h_min = min(c0.r, min(min(cx1.r, cx0.r), min(cz1.r, cz0.r)));
    float pos_y = lerp(c0.r, h_min, (arch == 4u || arch == 5u) ? 0.72f : 0.55f) - embed_m;
    float3 world_pos = float3(world_xz.x, pos_y, world_xz.y);

    float dist = length(world_pos - u.camera_pos_exp.xyz);
    float min_d = (arch == 0u) ? 1.55f : 0.42f;
    if (dist < min_d || dist > pc.grid_origin_cell.w) return;
    float pad = (arch == 0u) ? 0.85f : 0.40f;
    for (int p = 0; p < 4; ++p)
        if (dot(u.frustum_planes[p].xyz, world_pos) + u.frustum_planes[p].w < -pad) return;

    SurfaceClipmapSample surf = sample_surface_clipmap(clip_tex0, clip_tex1, lin_samp, world_xz, u.clip_origin_span.xy, u.clip_origin_span.w, pc.prop_cfg.w);

    // Ecological BiomeField coupling per species (includes shoulder cavity + shade moisture)
    float cx_trail = biome_trail_center_x(world_xz.y);
    float path_dist = abs(world_xz.x - cx_trail);
    float on_trail = eval_biome_path_fast(world_xz, pc.prop_cfg.w);
    float rut_cavity = smoothstep(0.55f, 1.05f, path_dist) * (1.0f - smoothstep(1.05f, 2.60f, path_dist));
    float moist_eff = saturate(surf.moisture + rut_cavity * 0.34f + (1.0f - surf.sun_exposure) * 0.18f);

    if (arch == 0u) { // Fern: damp/fertile margins outside stone trail (path_dist > 0.82m)
        if (path_dist < 0.86f || moist_eff < 0.45f || on_trail > 0.32f) return;
    } else if (arch == 1u) { // Clover: lush damp trail shoulders & around fern bases
        if (path_dist < 0.56f || path_dist > 3.4f || on_trail > 0.54f || moist_eff < 0.36f) return;
    } else if (arch == 2u) { // Mushrooms: moist shaded pockets (moisture > 0.60)
        if (path_dist < 0.62f || path_dist > 2.9f || on_trail > 0.48f || moist_eff < 0.60f) return;
    } else if (arch == 3u) { // Wildflowers: sunlit margins
        if (path_dist < 0.72f || path_dist > 3.4f || on_trail > 0.42f || surf.sun_exposure < 0.44f) return;
    } else if (arch == 4u) { // Fallen twigs: along trail shoulders & margins
        if (path_dist < 0.62f || path_dist > 2.6f || on_trail > 0.54f) return;
    } else { // Loose pebbles: trail shoulders right beside flagstones
        if (path_dist < 0.54f || path_dist > 2.1f || on_trail > 0.60f) return;
    }

    uint lod = (dist < 4.8f) ? 0u : ((dist < 9.5f) ? 1u : 2u);
    uint bucket = arch * GP_NUM_LODS + lod;
    uint slot = 0u;
    InterlockedAdd(io_args[bucket].instanceCount, 1u, slot);
    if (slot >= pc.prop_cfg.z) return;

    float3 up_n = normalize(lerp(float3(0.0f, 1.0f, 0.0f), surf.normal, align_w));
    PropInstance inst = {
        float4(world_pos, scale_m),
        float4(up_n, yaw),
        float4(surf.albedo, tint),
        float4(float(arch), surf.moisture, surf.sun_exposure, rnd_v)
    };
    out_instances[bucket * pc.prop_cfg.z + slot] = inst;
}

// Compute shader 2: Poisson-jittered multi-species scatter with non-overlapping cell strides
[shader("compute")] [numthreads(8, 8, 1)]
public void cs_scatter_props(
    uint3 tid : SV_DispatchThreadID,
    ConstantBuffer<GrassFrameUniforms> u,
    ConstantBuffer<PropScatterConfig> pc,
    Texture2D<float4> clip_tex0, Texture2D<float4> clip_tex1, SamplerState lin_samp,
    RWStructuredBuffer<PropInstance> out_instances,
    RWStructuredBuffer<DrawIndexedIndirectArgs> io_args
) {
    if (tid.x >= pc.prop_cfg.x || tid.y >= pc.prop_cfg.y) return;
    uint seed = pc.prop_cfg.w;
    float cell = pc.grid_origin_cell.z;
    float2 base_xz = pc.grid_origin_cell.xy;

    // 0. Ferns: stride 5 (0.625m grid) -> guaranteed non-overlapping rosettes
    if ((tid.x % 5u) == 0u && (tid.y % 5u) == 0u) {
        int2 c = int2(int(tid.x / 5u), int(tid.y / 5u));
        float2 jit = lerp(float2(0.18f), float2(0.82f), gp_hash22(c, seed ^ 0x11223344u));
        float2 wxz = base_xz + (float2(c) + jit) * (cell * 5.0f);
        float p = gp_hash21(c, seed ^ 0x55667788u);
        if (p < 0.62f) {
            float2 r2 = gp_hash22(c, seed ^ 0x99AABBCCu);
            float sc = lerp(0.55f, 1.05f, r2.x);
            gp_try_emit(0u, wxz, 0.22f * sc, 0.028f, 0.25f, sc, r2.y * GG_TAU, p, r2.x, u, pc, clip_tex0, clip_tex1, lin_samp, out_instances, io_args);
        }
    }

    // 1. Clover: stride 3 (0.375m grid, offset 1,1) -> organic FBM clustered mats (breaks grid FFT!)
    if ((tid.x % 3u) == 1u && (tid.y % 3u) == 1u) {
        int2 c = int2(int(tid.x / 3u), int(tid.y / 3u));
        float2 jit = lerp(float2(0.08f), float2(0.92f), gp_hash22(c, seed ^ 0x22334455u));
        float2 wxz = base_xz + (float2(c) + jit) * (cell * 3.0f);
        float cl_patch = bf_fbm2(wxz * 0.85f + float2(-1.7f, 3.4f), seed ^ 0xC10FE8u);
        float p = gp_hash21(c, seed ^ 0x66778899u);
        if (cl_patch > 0.42f && p < 0.86f) {
            float2 r2 = gp_hash22(c, seed ^ 0xAABBCCDDu);
            float sc = lerp(0.90f, 1.50f, r2.x);
            gp_try_emit(1u, wxz, 0.14f * sc, 0.012f, 0.65f, sc, r2.y * GG_TAU, p, r2.x, u, pc, clip_tex0, clip_tex1, lin_samp, out_instances, io_args);
        }
    }

    // 2. Mushrooms: stride 4 (0.50m grid, offset 2,0) -> moist shaded clusters
    if ((tid.x % 4u) == 2u && (tid.y % 4u) == 0u) {
        int2 c = int2(int(tid.x / 4u), int(tid.y / 4u));
        float2 jit = lerp(float2(0.15f), float2(0.85f), gp_hash22(c, seed ^ 0x33445566u));
        float2 wxz = base_xz + (float2(c) + jit) * (cell * 4.0f);
        float p = gp_hash21(c, seed ^ 0x778899AAu);
        if (p < 0.56f) {
            float2 r2 = gp_hash22(c, seed ^ 0xBBCCDDEEu);
            float sc = lerp(1.05f, 1.65f, r2.x);
            gp_try_emit(2u, wxz, 0.07f * sc, 0.010f, 0.22f, sc, r2.y * GG_TAU, p, r2.x, u, pc, clip_tex0, clip_tex1, lin_samp, out_instances, io_args);
        }
    }

    // 3. White Wildflowers: stride 5 (0.625m grid, offset 3,2) -> rare sunlit margin accents
    if ((tid.x % 5u) == 3u && (tid.y % 5u) == 2u) {
        int2 c = int2(int(tid.x / 5u), int(tid.y / 5u));
        float2 jit = lerp(float2(0.16f), float2(0.84f), gp_hash22(c, seed ^ 0x44556677u));
        float2 wxz = base_xz + (float2(c) + jit) * (cell * 5.0f);
        float p = gp_hash21(c, seed ^ 0x8899AABBu);
        if (p < 0.30f) {
            float2 r2 = gp_hash22(c, seed ^ 0xCCDDEEFFu);
            float sc = lerp(0.85f, 1.30f, r2.x);
            gp_try_emit(3u, wxz, 0.08f * sc, 0.010f, 0.25f, sc, r2.y * GG_TAU, p, r2.x, u, pc, clip_tex0, clip_tex1, lin_samp, out_instances, io_args);
        }
    }

    // 4. Fallen Twigs: stride 5 (0.625m grid, offset 0,3) -> organic branches on shoulders
    if ((tid.x % 5u) == 0u && (tid.y % 5u) == 3u) {
        int2 c = int2(int(tid.x / 5u), int(tid.y / 5u));
        float2 jit = lerp(float2(0.10f), float2(0.90f), gp_hash22(c, seed ^ 0x55667799u));
        float2 wxz = base_xz + (float2(c) + jit) * (cell * 5.0f);
        float p = gp_hash21(c, seed ^ 0x99AABBDDu);
        if (p < 0.58f) {
            float2 r2 = gp_hash22(c, seed ^ 0xDDEEFF11u);
            float sc = lerp(0.90f, 1.75f, r2.x);
            gp_try_emit(4u, wxz, 0.15f * sc, 0.012f, 0.85f, sc, r2.y * GG_TAU, p, r2.x, u, pc, clip_tex0, clip_tex1, lin_samp, out_instances, io_args);
        }
    }

    // 5. Loose Pebbles: stride 3 (0.375m grid, offset 2,2) -> asymmetric stones along borders
    if ((tid.x % 3u) == 2u && (tid.y % 3u) == 2u) {
        int2 c = int2(int(tid.x / 3u), int(tid.y / 3u));
        float2 jit = lerp(float2(0.15f), float2(0.85f), gp_hash22(c, seed ^ 0x667788AAu));
        float2 wxz = base_xz + (float2(c) + jit) * (cell * 3.0f);
        float p = gp_hash21(c, seed ^ 0xAABBCCEEu);
        if (p < 0.48f) {
            float2 r2 = gp_hash22(c, seed ^ 0xEEFF1122u);
            float sc = lerp(0.65f, 1.45f, r2.x);
            gp_try_emit(5u, wxz, 0.08f * sc, 0.012f, 0.82f, sc, r2.y * GG_TAU, p, r2.x, u, pc, clip_tex0, clip_tex1, lin_samp, out_instances, io_args);
        }
    }
}

static void gp_eval_vertex(
    PropVertex v, PropInstance inst, GrassFrameUniforms u,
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

    // Gentle organic vertex wind on foliage (0 on rigid twigs/pebbles)
    float w_wt = v.pos_wind.w;
    if (w_wt > 0.001f) {
        float time = u.camera_fwd_time.w;
        float2 wdir = normalize(u.wind_fog_cfg.xy + float2(1e-4f, 0.0f));
        float phase = dot(inst.pos_scale.xz, wdir) * 0.85f + time * 1.45f + inst.arch_var_wet.w * 6.28f;
        float sway = (sin(phase) * 0.65f + 0.35f + sin(time * 3.8f + lp.x * 8.0f + lp.z * 7.0f) * 0.22f)
                   * u.wind_fog_cfg.z * w_wt * sc * 0.14f;
        wp_local += float3(wdir.x * sway, -abs(sway) * 0.22f, wdir.y * sway);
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
    public float4 meta        : TEXCOORD5; // x=arch, y=ao, z=tint, w=local_y_norm
};

[shader("vertex")]
public float4 vs_prop_shadow(
    uint vid : SV_VertexID, uint iid : SV_InstanceID,
    ConstantBuffer<GrassFrameUniforms> u,
    ConstantBuffer<PropScatterConfig> pc,
    StructuredBuffer<PropVertex> prop_verts,
    StructuredBuffer<PropInstance> prop_instances,
    uniform uint bucket_id
) : SV_Position {
    float3 wp, wn;
    gp_eval_vertex(prop_verts[vid], prop_instances[bucket_id * pc.prop_cfg.z + iid], u, wp, wn);
    return mul(u.light_view_proj, float4(wp, 1.0f));
}

[shader("vertex")]
public PropVSOut vs_prop(
    uint vid : SV_VertexID, uint iid : SV_InstanceID,
    ConstantBuffer<GrassFrameUniforms> u,
    ConstantBuffer<PropScatterConfig> pc,
    StructuredBuffer<PropVertex> prop_verts,
    StructuredBuffer<PropInstance> prop_instances,
    uniform uint bucket_id
) {
    PropVertex v = prop_verts[vid];
    PropInstance inst = prop_instances[bucket_id * pc.prop_cfg.z + iid];
    float3 wp, wn;
    gp_eval_vertex(v, inst, u, wp, wn);
    float ly = saturate(v.pos_wind.y * 3.0f);
    PropVSOut o = {
        mul(u.view_proj, float4(wp, 1.0f)), wp, wn, inst.root_alb_tint.rgb,
        v.part_uv, mul(u.light_view_proj, float4(wp, 1.0f)),
        float4(inst.arch_var_wet.x, v.norm_ao.w, inst.root_alb_tint.w, ly)
    };
    return o;
}

[shader("fragment")]
public float4 fs_prop(
    PropVSOut inp,
    ConstantBuffer<GrassFrameUniforms> u,
    Texture2D<float> shd_tex, SamplerState shd_samp
) : SV_Target0 {
    uint arch = uint(inp.meta.x + 0.5f);
    float ao = saturate(inp.meta.y);
    float tint = inp.meta.z;
    float ly = inp.meta.w;
    float part = inp.part_uv.x, pu = inp.part_uv.y, pv = inp.part_uv.z, sss_m = inp.part_uv.w;

    float3 N = normalize(inp.normal_w);
    float3 V = normalize(u.camera_pos_exp.xyz - inp.world_pos);
    float3 L = normalize(u.light_dir_sun.xyz);
    if (arch != 4u && arch != 5u && dot(N, V) < 0.0f) N = -N;
    float3 H = normalize(V + L);

    float3 albedo = float3(0.06f, 0.10f, 0.03f);
    float rough = 0.65f;
    float3 sss_col = float3(0.0f);

    if (arch == 0u) { // Fern: deep natural forest-emerald pinnae + micro-vein grain + fibrous rachis
        float micro = bf_fbm2(inp.world_pos.xz * 22.0f, u.grid_cfg.w ^ 0xF381u);
        float3 base_f = lerp(float3(0.009f, 0.032f, 0.007f), float3(0.016f, 0.044f, 0.010f), tint);
        float3 tip_f  = lerp(float3(0.024f, 0.068f, 0.012f), float3(0.042f, 0.088f, 0.016f), tint);
        float3 frond  = lerp(base_f, tip_f, smoothstep(0.12f, 0.92f, pv)) * (0.76f + 0.46f * micro) * lerp(0.84f, 1.12f, pu);
        float3 stem   = float3(0.028f, 0.036f, 0.012f);
        albedo = (part < 0.5f) ? stem : frond;
        albedo = lerp(inp.root_albedo * 0.78f, albedo, smoothstep(0.0f, 0.26f, ly + pv * 0.35f));
        rough = (part < 0.5f) ? 0.80f : lerp(0.62f, 0.48f, pu);
        sss_col = float3(0.08f, 0.22f, 0.026f) * sss_m * 0.72f;
    } else if (arch == 1u) { // Clover: rich forest green trifoliate leaves with waxy sheen
        float3 c_dark = lerp(float3(0.014f, 0.048f, 0.011f), float3(0.022f, 0.066f, 0.015f), pv);
        float3 c_edge = lerp(float3(0.032f, 0.094f, 0.019f), float3(0.048f, 0.114f, 0.024f), tint);
        albedo = (part < 0.5f) ? float3(0.024f, 0.048f, 0.013f) : lerp(c_dark, c_edge, smoothstep(0.15f, 0.95f, pu));
        albedo = lerp(inp.root_albedo * 0.85f, albedo, smoothstep(0.0f, 0.24f, ly + 0.18f));
        rough = (part < 0.5f) ? 0.74f : 0.36f;
        sss_col = float3(0.08f, 0.20f, 0.028f) * sss_m * 0.58f;
    } else if (arch == 2u) { // Mushrooms: ochre/chestnut convex cap + pale cream stem + dark gills
        float3 cap_ctr = lerp(float3(0.16f, 0.085f, 0.032f), float3(0.24f, 0.125f, 0.046f), tint);
        float3 cap_rim = lerp(float3(0.28f, 0.180f, 0.082f), float3(0.36f, 0.230f, 0.105f), tint);
        if (part < 0.5f) { albedo = float3(0.46f, 0.40f, 0.30f); rough = 0.74f; }
        else if (part < 1.5f) { albedo = lerp(cap_ctr, cap_rim, smoothstep(0.15f, 0.95f, pu)); rough = 0.42f; sss_col = float3(0.22f, 0.13f, 0.04f) * 0.35f; }
        else { albedo = float3(0.14f, 0.10f, 0.065f); rough = 0.88f; }
        albedo = lerp(inp.root_albedo, albedo, smoothstep(0.0f, 0.18f, ly + 0.10f));
    } else if (arch == 3u) { // Wildflower: white 5-petal anemone + golden center + green leaves
        if (part < 0.5f) { albedo = float3(0.030f, 0.068f, 0.018f); rough = 0.68f; }
        else if (part < 1.5f) { albedo = float3(0.025f, 0.075f, 0.016f); rough = 0.52f; sss_col = float3(0.10f, 0.22f, 0.03f) * 0.5f; }
        else if (part < 2.5f) { albedo = lerp(float3(0.62f, 0.60f, 0.50f), float3(0.84f, 0.82f, 0.74f), pu); rough = 0.46f; sss_col = float3(0.42f, 0.40f, 0.30f) * 0.55f; }
        else { albedo = float3(0.58f, 0.42f, 0.055f); rough = 0.62f; }
    } else if (arch == 4u) { // Fallen Twig: dark weathered forest bark + subtle top moss
        float grain = bf_fbm2(inp.world_pos.xz * 24.0f, u.grid_cfg.w ^ 0x4B41u);
        float3 bark = lerp(float3(0.045f, 0.030f, 0.019f), float3(0.105f, 0.072f, 0.044f), grain * 0.7f + tint * 0.3f);
        float moss_t = smoothstep(0.55f, 0.88f, N.y) * smoothstep(0.48f, 0.78f, grain);
        albedo = lerp(bark, float3(0.055f, 0.078f, 0.024f), moss_t * 0.45f);
        albedo = lerp(inp.root_albedo * 0.80f, albedo, smoothstep(0.0f, 0.14f, ly + 0.08f));
        rough = lerp(0.90f, 0.78f, moss_t);
    } else { // Loose Pebble: cleaved weathered slate/river stone
        float grain = bf_fbm2(inp.world_pos.xz * 28.0f, u.grid_cfg.w ^ 0x5EBBu);
        float3 cool_s = float3(0.14f, 0.15f, 0.16f), warm_s = float3(0.20f, 0.18f, 0.14f);
        albedo = lerp(cool_s, warm_s, tint) * (0.78f + 0.42f * grain);
        albedo = lerp(inp.root_albedo * 0.90f, albedo, smoothstep(0.0f, 0.22f, ly + 0.05f));
        rough = clamp(0.68f + (grain - 0.5f) * 0.22f, 0.48f, 0.92f);
    }

    float shd = lerp(0.28f, 1.0f, gp_sample_shadow_pcf(shd_tex, shd_samp, inp.light_clip, 0.0012f));
    float dapple = eval_biome_sun_fast(inp.world_pos.xz, u.grid_cfg.w);
    float NdotL = saturate(dot(N, L) * 0.82f + 0.18f);
    float NdotV = max(dot(N, V), 0.06f);
    float3 spec = float3(lod_ggx_specular_h(half(saturate(dot(N, H))), half(NdotV), half(NdotL), half(saturate(dot(V, H))), half(rough), half3(0.032h)));
    float sss_v = pow(saturate(dot(V, -(L + N * 0.28f))), 3.0f) * 0.80f + 0.20f;
    float3 direct = (albedo * (NdotL / GG_PI) + spec * saturate(dot(N, L)) * 0.55f + sss_col * sss_v)
                  * (u.light_col_amb.rgb * (u.light_dir_sun.w * dapple * shd)) * ao;

    float3 env_d = lerp(float3(0.10f, 0.12f, 0.15f), float3(0.22f, 0.36f, 0.58f), saturate(N.y * 0.5f + 0.5f));
    half3 rad = half3(direct + albedo * env_d * (u.light_col_amb.w * ao));

    float dist = length(u.camera_pos_exp.xyz - inp.world_pos);
    half fog_t = half(1.0f - exp(-max(dist - 7.5f, 0.0f) * u.wind_fog_cfg.w));
    half3 fog_col = lerp(half3(0.16h, 0.20h, 0.26h), half3(0.92h, 0.60h, 0.28h), pow(saturate(dot(half3(-V), half3(L))), 2.6h));
    return float4(float3(lod_agx_h(lerp(rad, fog_col * half(u.light_dir_sun.w * 0.13f), fog_t) * half(u.camera_pos_exp.w))), 1.0f);
}
