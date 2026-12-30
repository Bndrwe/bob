// Bob Procedural Biome Generation — Layer 3 (W3B): Anti-Pop-In Props + GPU Interaction + Polish
// World-space grid anchoring (0 swimming), 65-95m Blue-Noise dither, elastic foliage bending,
// Lazy Physics Promotion flag (<1.5m twigs/pebbles), and natural forest-olive foliage shading.
// Targets: Metal MSL (macOS), Vulkan SPIR-V, D3D12 HLSL SM 6.0 (Windows). MIT/Apache-2.0.

module groundcover_props_gpu;

import biome_field;
import grass_gpu;
import ground_interaction;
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
    float vis = 0.0f;
    for (int y = -1; y <= 1; ++y) for (int x = -1; x <= 1; ++x)
        vis += (p.z - bias <= smap.SampleLevel(ssamp, uv + float2(float(x), float(y)) * (1.0f / 2048.0f), 0.0f)) ? 1.0f : 0.0f;
    return vis * (1.0f / 9.0f);
}

[shader("compute")] [numthreads(18, 1, 1)]
public void cs_clear_props_indirect(uint3 tid : SV_DispatchThreadID, StructuredBuffer<PropMeshRange> ranges, RWStructuredBuffer<DrawIndexedIndirectArgs> io_args) {
    if (tid.x >= GP_NUM_BUCKETS) return;
    PropMeshRange r = ranges[tid.x];
    DrawIndexedIndirectArgs a = { r.indexCount, 0u, r.indexStart, r.baseVertex, 0u };
    io_args[tid.x] = a;
}

static void gp_try_emit(
    uint arch, float2 world_xz, float footprint_r, float embed_m, float align_w,
    float scale_m, float yaw, float tint, float rnd_v,
    GrassFrameUniforms u, PropScatterConfig pc,
    Texture2D<float4> clip_tex0, Texture2D<float4> clip_tex1,
    Texture2D<float4> far_tex0,  Texture2D<float4> far_tex1, SamplerState lin_samp,
    RWStructuredBuffer<PropInstance> out_instances, RWStructuredBuffer<DrawIndexedIndirectArgs> io_args
) {
    float2 uv_c = (world_xz - u.clip_origin_span.xy) * u.clip_origin_span.w;
    float2 uv_f = (world_xz - u.far_origin_span.xy)  * u.far_origin_span.w;
    if (uv_f.x < 0.02f || uv_f.x > 0.98f || uv_f.y < 0.02f || uv_f.y > 0.98f) return;

    bool in_clip = (uv_c.x > 0.02f && uv_c.x < 0.98f && uv_c.y > 0.02f && uv_c.y < 0.98f);
    float f_min = 0.0f, pos_y = 0.0f;
    SurfaceClipmapSample surf;
    if (in_clip) {
        float duv = footprint_r * u.clip_origin_span.w;
        float4 c0 = clip_tex1.SampleLevel(lin_samp, uv_c, 0.0f);
        float4 cx1 = clip_tex1.SampleLevel(lin_samp, uv_c + float2(duv, 0.0f), 0.0f);
        float4 cx0 = clip_tex1.SampleLevel(lin_samp, uv_c - float2(duv, 0.0f), 0.0f);
        float4 cz1 = clip_tex1.SampleLevel(lin_samp, uv_c + float2(0.0f, duv), 0.0f);
        float4 cz0 = clip_tex1.SampleLevel(lin_samp, uv_c - float2(0.0f, duv), 0.0f);
        f_min = min(c0.a, min(min(cx1.a, cx0.a), min(cz1.a, cz0.a)));
        float h_min = min(c0.r, min(min(cx1.r, cx0.r), min(cz1.r, cz0.r)));
        pos_y = lerp(c0.r, h_min, (arch == 4u || arch == 5u) ? 0.72f : 0.55f) - embed_m;
        surf = sample_surface_clipmap(clip_tex0, clip_tex1, lin_samp, world_xz, u.clip_origin_span.xy, u.clip_origin_span.w, pc.prop_cfg.w);
    } else {
        float4 c0 = far_tex1.SampleLevel(lin_samp, uv_f, 0.0f);
        f_min = c0.a;
        pos_y = c0.r - embed_m;
        surf = sample_surface_clipmap(far_tex0, far_tex1, lin_samp, world_xz, u.far_origin_span.xy, u.far_origin_span.w, pc.prop_cfg.w);
    }

    float min_fert = (arch == 0u) ? 0.40f : ((arch == 4u || arch == 5u) ? 0.28f : 0.36f);
    if (f_min < min_fert) return;

    float3 world_pos = float3(world_xz.x, pos_y, world_xz.y);
    float dist = length(world_pos - u.camera_pos_exp.xyz);
    float min_d = max(pc.dist_range.x, (arch == 0u) ? 1.45f : 0.42f);
    if (dist < min_d || dist > pc.grid_origin_cell.w) return;
    float pad = (arch == 0u) ? 0.95f : 0.45f;
    for (int p = 0; p < 4; ++p)
        if (dot(u.frustum_planes[p].xyz, world_pos) + u.frustum_planes[p].w < -pad) return;

    float cx_trail = biome_trail_center_x(world_xz.y);
    float path_dist = abs(world_xz.x - cx_trail);
    float on_trail = eval_biome_path_fast(world_xz, pc.prop_cfg.w);
    float rut_cavity = smoothstep(0.55f, 1.05f, path_dist) * (1.0f - smoothstep(1.05f, 2.60f, path_dist));
    float moist_eff = saturate(surf.moisture + rut_cavity * 0.34f + (1.0f - surf.sun_exposure) * 0.18f);

    if (arch == 0u) { if (path_dist < 0.86f || moist_eff < 0.44f || on_trail > 0.32f) return; }
    else if (arch == 1u) { if (path_dist < 0.56f || path_dist > 5.5f || on_trail > 0.54f || moist_eff < 0.36f) return; }
    else if (arch == 2u) { if (path_dist < 0.62f || path_dist > 2.9f || on_trail > 0.48f || moist_eff < 0.60f) return; }
    else if (arch == 3u) { if (path_dist < 0.72f || path_dist > 3.6f || on_trail > 0.42f || surf.sun_exposure < 0.44f) return; }
    else if (arch == 4u) { if (path_dist < 0.62f || path_dist > 2.6f || on_trail > 0.54f) return; }
    else                 { if (path_dist < 0.54f || path_dist > 2.1f || on_trail > 0.60f) return; }

    uint lod = (dist < 6.0f) ? 0u : ((dist < 18.0f) ? 1u : 2u);
    uint bucket = arch * GP_NUM_LODS + lod;
    uint slot = 0u;
    InterlockedAdd(io_args[bucket].instanceCount, 1u, slot);
    if (slot >= pc.prop_cfg.z) return;

    // Hook de Lazy Physics Promotion: flag twigs/pebbles within < 1.5m of player for Aethera C++23 Rigid Body promotion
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
}

// Compute shader 2: World-space anchored Poisson-jittered multi-species scatter (0 swimming!)
[shader("compute")] [numthreads(8, 8, 1)]
public void cs_scatter_props(
    uint3 tid : SV_DispatchThreadID,
    ConstantBuffer<GrassFrameUniforms> u,
    ConstantBuffer<PropScatterConfig> pc,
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
    if ((tid.x % 5u) == 0u && (tid.y % 5u) == 0u) {
        float cs = cell * 5.0f;
        int2 wc = int2(floor(base_xz / cs)) + int2(int(tid.x / 5u), int(tid.y / 5u));
        float2 jit = lerp(float2(0.18f), float2(0.82f), gp_hash22(wc, seed ^ 0x11223344u));
        float2 wxz = (float2(wc) + jit) * cs;
        float p = gp_hash21(wc, seed ^ 0x55667788u);
        if (p < (is_far ? 0.45f : 0.62f)) {
            float2 r2 = gp_hash22(wc, seed ^ 0x99AABBCCu);
            float sc = lerp(0.58f, 1.08f, r2.x) * (is_far ? 1.25f : 1.0f);
            gp_try_emit(0u, wxz, 0.22f * sc, 0.028f, 0.25f, sc, r2.y * GG_TAU, p, r2.x, u, pc, clip_tex0, clip_tex1, far_tex0, far_tex1, lin_samp, out_instances, io_args);
        }
    }

    // 1. Clover: world-anchored stride 3
    if ((tid.x % 3u) == 1u && (tid.y % 3u) == 1u) {
        float cs = cell * 3.0f;
        int2 wc = int2(floor(base_xz / cs)) + int2(int(tid.x / 3u), int(tid.y / 3u));
        float2 jit = lerp(float2(0.08f), float2(0.92f), gp_hash22(wc, seed ^ 0x22334455u));
        float2 wxz = (float2(wc) + jit) * cs;
        float cl_patch = bf_fbm2(wxz * 0.85f + float2(-1.7f, 3.4f), seed ^ 0xC10FE8u);
        float p = gp_hash21(wc, seed ^ 0x66778899u);
        if (cl_patch > 0.42f && p < (is_far ? 0.48f : 0.86f)) {
            float2 r2 = gp_hash22(wc, seed ^ 0xAABBCCDDu);
            float sc = lerp(0.90f, 1.50f, r2.x) * (is_far ? 1.35f : 1.0f);
            gp_try_emit(1u, wxz, 0.14f * sc, 0.012f, 0.65f, sc, r2.y * GG_TAU, p, r2.x, u, pc, clip_tex0, clip_tex1, far_tex0, far_tex1, lin_samp, out_instances, io_args);
        }
    }

    if (is_far) return; // Small near-field props only in near cascade

    // 2. Mushrooms: world-anchored stride 4
    if ((tid.x % 4u) == 2u && (tid.y % 4u) == 0u) {
        float cs = cell * 4.0f;
        int2 wc = int2(floor(base_xz / cs)) + int2(int(tid.x / 4u), int(tid.y / 4u));
        float2 jit = lerp(float2(0.15f), float2(0.85f), gp_hash22(wc, seed ^ 0x33445566u));
        float2 wxz = (float2(wc) + jit) * cs;
        float p = gp_hash21(wc, seed ^ 0x778899AAu);
        if (p < 0.56f) {
            float2 r2 = gp_hash22(wc, seed ^ 0xBBCCDDEEu);
            float sc = lerp(1.05f, 1.65f, r2.x);
            gp_try_emit(2u, wxz, 0.07f * sc, 0.010f, 0.22f, sc, r2.y * GG_TAU, p, r2.x, u, pc, clip_tex0, clip_tex1, far_tex0, far_tex1, lin_samp, out_instances, io_args);
        }
    }

    // 3. White Wildflowers: world-anchored stride 5
    if ((tid.x % 5u) == 3u && (tid.y % 5u) == 2u) {
        float cs = cell * 5.0f;
        int2 wc = int2(floor(base_xz / cs)) + int2(int(tid.x / 5u), int(tid.y / 5u));
        float2 jit = lerp(float2(0.16f), float2(0.84f), gp_hash22(wc, seed ^ 0x44556677u));
        float2 wxz = (float2(wc) + jit) * cs;
        float p = gp_hash21(wc, seed ^ 0x8899AABBu);
        if (p < 0.30f) {
            float2 r2 = gp_hash22(wc, seed ^ 0xCCDDEEFFu);
            float sc = lerp(0.85f, 1.30f, r2.x);
            gp_try_emit(3u, wxz, 0.08f * sc, 0.010f, 0.25f, sc, r2.y * GG_TAU, p, r2.x, u, pc, clip_tex0, clip_tex1, far_tex0, far_tex1, lin_samp, out_instances, io_args);
        }
    }

    // 4. Fallen Twigs: world-anchored stride 5
    if ((tid.x % 5u) == 0u && (tid.y % 5u) == 3u) {
        float cs = cell * 5.0f;
        int2 wc = int2(floor(base_xz / cs)) + int2(int(tid.x / 5u), int(tid.y / 5u));
        float2 jit = lerp(float2(0.10f), float2(0.90f), gp_hash22(wc, seed ^ 0x55667799u));
        float2 wxz = (float2(wc) + jit) * cs;
        float p = gp_hash21(wc, seed ^ 0x99AABBDDu);
        if (p < 0.58f) {
            float2 r2 = gp_hash22(wc, seed ^ 0xDDEEFF11u);
            float sc = lerp(0.90f, 1.75f, r2.x);
            gp_try_emit(4u, wxz, 0.15f * sc, 0.012f, 0.85f, sc, r2.y * GG_TAU, p, r2.x, u, pc, clip_tex0, clip_tex1, far_tex0, far_tex1, lin_samp, out_instances, io_args);
        }
    }

    // 5. Loose Pebbles: world-anchored stride 3
    if ((tid.x % 3u) == 2u && (tid.y % 3u) == 2u) {
        float cs = cell * 3.0f;
        int2 wc = int2(floor(base_xz / cs)) + int2(int(tid.x / 3u), int(tid.y / 3u));
        float2 jit = lerp(float2(0.15f), float2(0.85f), gp_hash22(wc, seed ^ 0x667788AAu));
        float2 wxz = (float2(wc) + jit) * cs;
        float p = gp_hash21(wc, seed ^ 0xAABBCCEEu);
        if (p < 0.48f) {
            float2 r2 = gp_hash22(wc, seed ^ 0xEEFF1122u);
            float sc = lerp(0.65f, 1.45f, r2.x);
            gp_try_emit(5u, wxz, 0.08f * sc, 0.012f, 0.82f, sc, r2.y * GG_TAU, p, r2.x, u, pc, clip_tex0, clip_tex1, far_tex0, far_tex1, lin_samp, out_instances, io_args);
        }
    }
}

static void gp_eval_vertex(
    PropVertex v, PropInstance inst, GrassFrameUniforms u,
    StructuredBuffer<InteractionImpulse> impulses,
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

        // GPU Interaction: elastic bending of ferns, clovers & wildflowers on footsteps/body/gusts
        uint imp_cnt = uint(u.player_pos_imp.w + 0.5f);
        if (imp_cnt > 0u) {
            uint arch = uint(inst.arch_var_wet.x + 0.5f) & 15u;
            float stiff = (arch == 0u) ? 1.15f : 0.82f;
            float3 bend = gi_eval_foliage_bend(inst.pos_scale.xyz, stiff, impulses, imp_cnt);
            wp_local += bend * (w_wt * sc * 0.42f);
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
    public float4 meta        : TEXCOORD5; // x=arch_packed, y=ao, z=tint, w=local_y_norm
};

[shader("vertex")]
public float4 vs_prop_shadow(uint vid : SV_VertexID, uint iid : SV_InstanceID, ConstantBuffer<GrassFrameUniforms> u, ConstantBuffer<PropScatterConfig> pc,
                             StructuredBuffer<PropVertex> prop_verts, StructuredBuffer<PropInstance> prop_instances, StructuredBuffer<InteractionImpulse> impulses, uniform uint bucket_id) : SV_Position {
    float3 wp, wn;
    gp_eval_vertex(prop_verts[vid], prop_instances[bucket_id * pc.prop_cfg.z + iid], u, impulses, wp, wn);
    return mul(u.light_view_proj, float4(wp, 1.0f));
}

[shader("vertex")]
public PropVSOut vs_prop(uint vid : SV_VertexID, uint iid : SV_InstanceID, ConstantBuffer<GrassFrameUniforms> u, ConstantBuffer<PropScatterConfig> pc,
                         StructuredBuffer<PropVertex> prop_verts, StructuredBuffer<PropInstance> prop_instances, StructuredBuffer<InteractionImpulse> impulses, uniform uint bucket_id) {
    PropVertex v = prop_verts[vid]; PropInstance inst = prop_instances[bucket_id * pc.prop_cfg.z + iid];
    float3 wp, wn; gp_eval_vertex(v, inst, u, impulses, wp, wn);
    PropVSOut o = { mul(u.view_proj, float4(wp, 1.0f)), wp, wn, inst.root_alb_tint.rgb,
                    v.part_uv, mul(u.light_view_proj, float4(wp, 1.0f)),
                    float4(inst.arch_var_wet.x, v.norm_ao.w, inst.root_alb_tint.w, saturate(v.pos_wind.y * 3.0f)) };
    return o;
}

[shader("fragment")]
public float4 fs_prop(
    PropVSOut inp,
    ConstantBuffer<GrassFrameUniforms> u,
    Texture2D<float> shd_tex, SamplerState shd_samp
) : SV_Target0 {
    uint arch = uint(inp.meta.x + 0.5f) & 15u;
    float dist = length(u.camera_pos_exp.xyz - inp.world_pos);
    // Rule 4: Blue-Noise Screen-Space Dither (smooth dissolve 65-95m for ferns/clovers, 22-30m for small props)
    float d_start = (arch <= 1u) ? 65.0f : 22.0f;
    float d_end   = (arch <= 1u) ? 95.0f : 30.0f;
    float fade = 1.0f - smoothstep(d_start, d_end, dist);
    if (fade < 0.999f && fade <= gi_blue_noise(inp.clip_pos.xy)) discard;

    float ao = saturate(inp.meta.y), tint = inp.meta.z, ly = inp.meta.w;
    float part = inp.part_uv.x, pu = inp.part_uv.y, pv = inp.part_uv.z, sss_m = inp.part_uv.w;

    float3 N = normalize(inp.normal_w);
    float3 V = normalize(u.camera_pos_exp.xyz - inp.world_pos);
    float3 L = normalize(u.light_dir_sun.xyz);
    if (arch != 4u && arch != 5u && dot(N, V) < 0.0f) N = -N;
    float3 H = normalize(V + L);

    float3 albedo = float3(0.05f, 0.08f, 0.025f);
    float rough = 0.68f;
    float3 sss_col = float3(0.0f);

    if (arch == 0u) { // Polished Fern: muted natural forest-olive, longitudinal veins, drier ochre-olive tips, matte 0.58-0.78
        float micro = bf_fbm2(inp.world_pos.xz * 24.0f, u.grid_cfg.w ^ 0xF381u);
        float vein = 0.5f + 0.5f * sin(pu * 22.0f + pv * 5.0f);
        float3 base_f = lerp(float3(0.012f, 0.029f, 0.008f), float3(0.020f, 0.038f, 0.011f), tint);
        float3 mid_f  = lerp(float3(0.026f, 0.052f, 0.013f), float3(0.042f, 0.064f, 0.016f), tint);
        float3 dry_tip = float3(0.072f, 0.068f, 0.020f);
        float3 frond = lerp(base_f, mid_f, smoothstep(0.10f, 0.80f, pv));
        frond = lerp(frond, dry_tip, smoothstep(0.68f, 1.0f, pv) * (0.28f + 0.40f * tint));
        frond *= (0.80f + 0.34f * micro) * lerp(0.86f, 1.08f, vein * 0.6f + pu * 0.4f);
        albedo = (part < 0.5f) ? float3(0.030f, 0.034f, 0.014f) : frond;
        albedo = lerp(inp.root_albedo * 0.78f, albedo, smoothstep(0.0f, 0.26f, ly + pv * 0.35f));
        rough = (part < 0.5f) ? 0.82f : clamp(lerp(0.74f, 0.58f, vein) + (micro - 0.5f) * 0.12f, 0.56f, 0.78f);
        sss_col = float3(0.075f, 0.145f, 0.022f) * sss_m * 0.62f;
    } else if (arch == 1u) { // Polished Clover: natural olive-forest green + pale V-chevron crescent + matte 0.56-0.74
        float micro = bf_fbm2(inp.world_pos.xz * 28.0f, u.grid_cfg.w ^ 0xC10Fu);
        float chevron = smoothstep(0.32f, 0.48f, pu) * smoothstep(0.68f, 0.50f, pu);
        float3 c_dark = lerp(float3(0.015f, 0.036f, 0.010f), float3(0.024f, 0.048f, 0.013f), pv);
        float3 c_edge = lerp(float3(0.032f, 0.062f, 0.016f), float3(0.048f, 0.072f, 0.020f), tint);
        float3 leaf_c = lerp(c_dark, c_edge, smoothstep(0.15f, 0.92f, pu));
        leaf_c = lerp(leaf_c, leaf_c * 1.42f + float3(0.012f, 0.016f, 0.008f), chevron * 0.45f);
        albedo = (part < 0.5f) ? float3(0.026f, 0.040f, 0.013f) : leaf_c * (0.86f + 0.28f * micro);
        albedo = lerp(inp.root_albedo * 0.85f, albedo, smoothstep(0.0f, 0.24f, ly + 0.18f));
        rough = (part < 0.5f) ? 0.78f : clamp(0.62f + (micro - 0.5f) * 0.16f, 0.55f, 0.76f);
        sss_col = float3(0.075f, 0.140f, 0.024f) * sss_m * 0.50f;
    } else if (arch == 2u) { // Polished Mushrooms: organic speckled/mottled chestnut-ochre cap + fibrous rim
        float spot_n = bf_fbm2(inp.world_pos.xz * 42.0f + float2(tint * 7.0f, pv * 3.0f), u.grid_cfg.w ^ 0x4D55u);
        float spots = smoothstep(0.60f, 0.78f, spot_n);
        float3 cap_ctr = lerp(float3(0.13f, 0.068f, 0.026f), float3(0.21f, 0.105f, 0.038f), tint);
        float3 cap_rim = lerp(float3(0.25f, 0.165f, 0.078f), float3(0.34f, 0.220f, 0.100f), tint);
        if (part < 0.5f) { albedo = float3(0.42f, 0.36f, 0.27f) * (0.88f + 0.22f * spot_n); rough = 0.78f; }
        else if (part < 1.5f) {
            albedo = lerp(cap_ctr, cap_rim, smoothstep(0.18f, 0.94f, pu));
            albedo = lerp(albedo, float3(0.38f, 0.31f, 0.21f), spots * 0.38f) * lerp(0.88f, 1.06f, sin(pv * 18.0f) * 0.5f + 0.5f);
            rough = clamp(lerp(0.54f, 0.74f, pu) + spots * 0.08f, 0.52f, 0.78f);
            sss_col = float3(0.20f, 0.12f, 0.038f) * 0.32f;
        } else { albedo = float3(0.13f, 0.095f, 0.060f); rough = 0.88f; }
        albedo = lerp(inp.root_albedo, albedo, smoothstep(0.0f, 0.18f, ly + 0.10f));
    } else if (arch == 3u) { // Wildflower: white 5-petal anemone + golden center + natural olive leaves
        if (part < 0.5f) { albedo = float3(0.026f, 0.052f, 0.015f); rough = 0.72f; }
        else if (part < 1.5f) { albedo = float3(0.022f, 0.056f, 0.014f); rough = 0.62f; sss_col = float3(0.08f, 0.15f, 0.024f) * 0.45f; }
        else if (part < 2.5f) { albedo = lerp(float3(0.60f, 0.58f, 0.48f), float3(0.82f, 0.80f, 0.72f), pu); rough = 0.56f; sss_col = float3(0.40f, 0.38f, 0.28f) * 0.52f; }
        else { albedo = float3(0.56f, 0.40f, 0.052f); rough = 0.66f; }
    } else if (arch == 4u) { // Fallen Twig: dark weathered forest bark + subtle top moss
        float grain = bf_fbm2(inp.world_pos.xz * 24.0f, u.grid_cfg.w ^ 0x4B41u);
        float3 bark = lerp(float3(0.045f, 0.030f, 0.019f), float3(0.105f, 0.072f, 0.044f), grain * 0.7f + tint * 0.3f);
        float moss_t = smoothstep(0.55f, 0.88f, N.y) * smoothstep(0.48f, 0.78f, grain);
        albedo = lerp(bark, float3(0.050f, 0.068f, 0.022f), moss_t * 0.45f);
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
    float3 direct = (albedo * (NdotL / GG_PI) + spec * saturate(dot(N, L)) * 0.50f + sss_col * sss_v)
                  * (u.light_col_amb.rgb * (u.light_dir_sun.w * dapple * shd)) * ao;

    float3 env_d = lerp(float3(0.10f, 0.12f, 0.15f), float3(0.22f, 0.36f, 0.58f), saturate(N.y * 0.5f + 0.5f));
    half3 rad = half3(direct + albedo * env_d * (u.light_col_amb.w * ao));

    half fog_t = half(1.0f - exp(-max(dist - 12.0f, 0.0f) * u.wind_fog_cfg.w));
    half3 fog_col = lerp(half3(0.16h, 0.20h, 0.26h), half3(0.92h, 0.60h, 0.28h), pow(saturate(dot(half3(-V), half3(L))), 2.6h));
    return float4(float3(lod_agx_h(lerp(rad, fog_col * half(u.light_dir_sun.w * 0.13f), fog_t) * half(u.camera_pos_exp.w))), 1.0f);
}
