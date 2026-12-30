// Bob Unified Forest + Biome Onda 3C Understory Shaders
// Layer 2: GPU 3-Profile Bezier Grass + Voronoi Inner Clump AO + Trunk/Rock Exclusion
// Layer 3: Biome Onda 3C 8-Species Botanical Props (direct import of biome_props_shading.slang!)
// Layer 3B: V-Folded 3D Loose Fallen Leaves (0 alpha cards!)
// Targets: Metal MSL (macOS), Vulkan SPIR-V, D3D12 HLSL SM 6.0 (Windows). MIT / Apache-2.0.

module forest_understory;

import forest_render;
import biome_props_shading;

static const float FU_PI  = 3.14159265358979323846f;
static const float FU_TAU = 6.28318530717958647692f;

public struct GrassIndirectArgs { public uint vertexCount, instanceCount, vertexStart, baseInstance; };
public struct ForestGrassBlade { public float4 pos_height, root_alb_width, gnorm_bend, yaw_tilt_tint_dry; };
public struct GrassScatterParams {
    public int4   base_cell_dims;   // xy = snapped world cell origin, zw = grid_w, grid_h
    public float4 cell_dist_tier;   // x = cell_m, y = min_dist, z = max_dist, w = tier_id
    public uint4  cfg_excl_seed;    // x = max_per_tier, y = excl_count, z = seed, w = pad
    public float4 frustum_planes[6];
};
public struct PropVertex { public float4 pos_wind, norm_ao, part_uv; };
public struct ForestPropInstance { public float4 pos_scale, gnorm_yaw, root_alb_tint, arch_var_wet; };
public struct ForestLooseLeaf { public float4 pos_yaw, rot_size_seed; };

static uint fu_pcg(uint v) { uint s = v * 747796405u + 2891336453u; uint w = ((s >> ((s >> 28u) + 4u)) ^ s) * 277803737u; return (w >> 22u) ^ w; }
static float2 fu_hash22(int2 p, uint seed) { uint h1 = fu_pcg(asuint(p.x) ^ fu_pcg(asuint(p.y) ^ (seed * 0x9E3779B9u))); return float2(h1 & 0x00FFFFFFu, fu_pcg(h1 ^ 0x85EBCA6Bu) & 0x00FFFFFFu) * (1.0f / 16777216.0f); }
static float fu_hash21(int2 p, uint seed) { return float(fu_pcg(asuint(p.x) ^ fu_pcg(asuint(p.y) ^ (seed * 0xC2B2AE35u))) & 0x00FFFFFFu) * (1.0f / 16777216.0f); }
struct VoronoiClump { float2 center_xz; float dist_norm, height_scale, tint, lean_yaw, dryness; };

static VoronoiClump fu_eval_clump(float2 world_xz, float clump_size_m, uint seed) {
    float2 q = world_xz / max(clump_size_m, 0.05f), f = frac(q), best_pt = float2(0.5f, 0.5f);
    int2 base = int2(floor(q)), best_cell = base;
    float best_d2 = 1e9f;
    for (int dy = -1; dy <= 1; ++dy) for (int dx = -1; dx <= 1; ++dx) {
        int2 cell = base + int2(dx, dy);
        float2 pt = float2(float(dx), float(dy)) + lerp(float2(0.14f), float2(0.86f), fu_hash22(cell, seed ^ 0x517CC1B7u));
        float d2 = dot(f - pt, f - pt);
        if (d2 < best_d2) { best_d2 = d2; best_cell = cell; best_pt = pt; }
    }
    float2 r1 = fu_hash22(best_cell, seed ^ 0x9E3779B9u), r2 = fu_hash22(best_cell, seed ^ 0x27D4EB2Fu);
    VoronoiClump c = { (float2(base) + best_pt) * clump_size_m, saturate(sqrt(best_d2) * 1.45f),
                       lerp(0.58f, 1.38f, r1.x), r1.y, r2.x * FU_TAU, r2.y };
    return c;
}

// =============================================================================
// LAYER 2: GPU 3-PROFILE BEZIER GRASS (Onda 3C + Trunk/Log/Boulder Exclusion)
// =============================================================================
[shader("compute")] [numthreads(2, 1, 1)]
public void cs_clear_grass_indirect(uint3 tid : SV_DispatchThreadID, RWStructuredBuffer<GrassIndirectArgs> io_args) {
    if (tid.x >= 2u) return;
    static const uint kVerts[2] = { 7u, 5u }; // Tier 0 = 3-seg Bezier (7v), Tier 1 = 2-seg Bezier (5v)
    GrassIndirectArgs a = { kVerts[tid.x], 0u, 0u, 0u };
    io_args[tid.x] = a;
}

[shader("compute")] [numthreads(8, 8, 1)]
public void cs_scatter_forest_grass(
    uint3 tid : SV_DispatchThreadID,
    ConstantBuffer<ForestUniforms> u,
    ConstantBuffer<GrassScatterParams> sc,
    StructuredBuffer<float4> exclusions,
    RWStructuredBuffer<ForestGrassBlade> out_blades,
    RWStructuredBuffer<GrassIndirectArgs> io_args
) {
    if (tid.x >= uint(sc.base_cell_dims.z) || tid.y >= uint(sc.base_cell_dims.w)) return;
    uint seed = sc.cfg_excl_seed.z;
    int2 wc = sc.base_cell_dims.xy + int2(int(tid.x), int(tid.y));
    float2 jit = fu_hash22(wc, seed ^ 0x13579BDFu) * 2.45f - 0.72f;
    float2 wxz = (float2(wc) + jit) * sc.cell_dist_tier.x;

    float wy = forest_terrain_y(wxz);
    float3 root_pos = float3(wxz.x, wy - 0.006f, wxz.y);
    float dist = length(root_pos - u.camera_pos_exp.xyz);
    uint tier = uint(sc.cell_dist_tier.w + 0.5f);
    float h_lod = fu_hash21(wc, seed ^ 0x91E10DA5u);
    float d_min = (tier == 0u) ? 0.35f : (sc.cell_dist_tier.y + (h_lod - 0.5f) * 2.5f);
    float d_max = sc.cell_dist_tier.z + (h_lod - 0.5f) * ((tier == 0u) ? 2.5f : 5.0f);
    if (dist < d_min || dist > d_max) return;

    for (int p = 0; p < 6; ++p)
        if (dot(sc.frustum_planes[p].xyz, root_pos) + sc.frustum_planes[p].w < -0.45f) return;

    // HARD EXCLUSION: 0 grass blades pierce tree trunks, fallen logs, or granite boulders!
    // Also detect near-trunk / near-log edge boost so woodland grass tufts hug root collars naturally.
    uint excl_n = sc.cfg_excl_seed.y;
    float edge_boost = 0.0f;
    for (uint i = 0u; i < excl_n; ++i) {
        float4 ex = exclusions[i];
        float2 d = wxz - ex.xy;
        float d2 = dot(d, d);
        float r = ex.z;
        if (d2 < r * r) return;
        float r_outer = r + 1.15f;
        if (d2 < r_outer * r_outer) {
            float dn = (sqrt(d2) - r) / 1.15f;
            edge_boost = max(edge_boost, (1.0f - dn) * (1.0f - dn));
        }
    }

    // Ecological woodland distribution: lush in sunlit glade + moss edges + around trunks/logs, sparse in deep shade
    float glade_x = abs(wxz.x - 1.2f * sin(wxz.y * 0.08f));
    float glade_w = smoothstep(8.5f, 1.6f, glade_x) * smoothstep(-36.0f, -16.0f, wxz.y);
    float moss_n = fr_vnoise(wxz * 0.44f + float2(3.1f, 7.4f)) * 0.65f + fr_vnoise(wxz * 1.55f) * 0.35f;
    float tuft_n = fr_vnoise(wxz * 0.82f + float2(-2.7f, 5.1f));
    float habitat = saturate(glade_w * 0.92f + edge_boost * 0.96f + smoothstep(0.38f, 0.74f, moss_n) * 0.78f);
    if (habitat < 0.16f) return;

    VoronoiClump clump = fu_eval_clump(wxz, 0.34f, seed);
    float clump_mask = (tier == 0u) ? (1.0f - smoothstep(0.52f, 0.98f, clump.dist_norm))
                                    : lerp(0.58f, 1.0f, 1.0f - clump.dist_norm);
    if (clump_mask < 0.10f) return;

    float keep_prob = saturate(habitat * lerp(0.68f, 1.15f, clump_mask) * lerp(0.70f, 1.20f, tuft_n));
    if (tier == 1u) keep_prob *= lerp(0.92f, 0.48f, saturate((dist - 14.0f) / 24.0f));
    if (fu_hash21(wc, seed ^ 0xA5A55A5Au) > keep_prob) return;

    uint burst_n = (tier == 0u && dist < 11.0f && (edge_boost > 0.25f || glade_w > 0.35f)) ? 2u : 1u;
    for (uint bi = 0u; bi < burst_n; ++bi) {
        float2 rnd = fu_hash22(wc + int2(17 + int(bi) * 23, 31 + int(bi) * 19), seed ^ 0xF00DCAFEu);
        float2 sub_xz = wxz + ((bi > 0u) ? ((rnd - 0.5f) * 0.045f) : float2(0.0f));
        float2 from_c = sub_xz - clump.center_xz;
        float radial_yaw = (dot(from_c, from_c) > 1e-6f) ? atan2(from_c.y, from_c.x) : clump.lean_yaw;
        float yaw = lerp(clump.lean_yaw, radial_yaw, 0.68f) + (rnd.x - 0.5f) * 1.15f;

        // 3 Onda 3C botanical grass profiles: (0) 65% fine curved, (1) 22% broad low forest leaf, (2) 13% dry golden stalk
        float prof_r = fu_hash21(wc + int2(29 + int(bi) * 11, 13), seed ^ 0xB1AD33u);
        uint prof_id = (prof_r < 0.65f) ? 0u : ((prof_r < 0.87f) ? 1u : 2u);
        float h_prof = (prof_id == 1u) ? 0.72f : ((prof_id == 2u) ? 1.24f : 1.00f);
        float w_prof = (prof_id == 1u) ? 2.05f : ((prof_id == 2u) ? 0.78f : 1.00f);
        float w_mult = (tier == 0u) ? lerp(1.05f, 1.95f, saturate(dist / 14.0f))
                                    : lerp(2.80f, 5.20f, saturate((dist - 14.0f) / 24.0f));
        float far_fade = (tier == 1u) ? smoothstep(d_max, d_max - 6.0f, dist) : 1.0f;
        float height_m = (0.12f + 0.21f * rnd.y) * clump.height_scale * lerp(0.75f, 1.22f, clump_mask)
                       * lerp(0.88f, 1.25f, edge_boost) * h_prof * far_fade;
        float width_m  = lerp(0.0026f, 0.0044f, rnd.x) * w_prof * w_mult;
        float tilt = lerp(0.26f, 0.72f, clump.dist_norm * 0.55f + rnd.y * 0.45f) * ((prof_id == 1u) ? 1.15f : 1.0f);
        float bend = lerp(0.30f, 0.76f, rnd.x) * (0.72f + 0.48f * tilt) * ((prof_id == 1u) ? 1.25f : 1.0f);
        float dry_v = (prof_id == 2u) ? lerp(0.86f, 1.0f, rnd.y) : ((prof_id == 1u) ? clump.dryness * 0.25f : clump.dryness);

        float3 gn = forest_terrain_normal(sub_xz);
        float sub_y = (bi > 0u) ? (forest_terrain_y(sub_xz) - 0.006f) : root_pos.y;
        float moss_f = smoothstep(0.45f, 0.78f, moss_n + 0.14f * glade_w);
        float3 root_alb = lerp(float3(0.052f, 0.034f, 0.017f), float3(0.028f, 0.064f, 0.014f), moss_f * 0.68f);

        uint slot = 0u;
        InterlockedAdd(io_args[tier].instanceCount, 1u, slot);
        if (slot >= sc.cfg_excl_seed.x) return;

        ForestGrassBlade b;
        b.pos_height        = float4(sub_xz.x, sub_y, sub_xz.y, height_m);
        b.root_alb_width    = float4(root_alb, width_m);
        b.gnorm_bend        = float4(gn, bend);
        b.yaw_tilt_tint_dry = float4(yaw, tilt, float(prof_id) + saturate(clump.tint) * 0.95f,
                                     floor(saturate(clump.dist_norm) * 15.0f) + saturate(dry_v) * 0.95f);
        out_blades[tier * sc.cfg_excl_seed.x + slot] = b;
    }
}

static void fu_eval_bezier(
    ForestGrassBlade b, uint vid, uint tier_id, ForestUniforms u,
    out float3 out_wp, out float3 out_n, out float out_side, out float out_t, out float out_cov
) {
    uint total_v = (tier_id == 0u) ? 7u : 5u;
    uint segs = (total_v - 1u) / 2u;
    bool is_tip = (vid == total_v - 1u);
    float t = is_tip ? 1.0f : (float(vid / 2u) / float(segs));
    float side = is_tip ? 0.0f : ((vid & 1u) == 0u ? -1.0f : 1.0f);

    float3 root = b.pos_height.xyz;
    float h = b.pos_height.w, w0 = b.root_alb_width.w, yaw = b.yaw_tilt_tint_dry.x;
    float tilt = b.yaw_tilt_tint_dry.y, bend = b.gnorm_bend.w;
    float3 dir_xz = float3(cos(yaw), 0.0f, sin(yaw));
    float3 side_v = float3(-dir_xz.z, 0.0f, dir_xz.x);
    float3 up_v   = normalize(lerp(float3(0.0f, 1.0f, 0.0f), b.gnorm_bend.xyz, 0.30f));

    float time = u.camera_fwd_time.w;
    float2 wdir = normalize(u.wind_fog_cfg.xy + float2(1e-4f, 0.0f));
    float w_wave = sin(dot(root.xz, wdir) * 0.62f + time * 1.55f) * 0.65f + 0.35f
                 + sin(time * 4.3f + root.x * 5.7f + root.z * 6.3f) * 0.25f;
    float3 wind_off = float3(wdir.x, -0.20f, wdir.y) * (w_wave * u.wind_fog_cfg.z * h * 0.34f);

    float3 p0 = float3(0.0f);
    float3 p1 = up_v * (h * 0.42f) + dir_xz * (h * tilt * 0.22f);
    float3 p2 = up_v * (h * 0.80f) + dir_xz * (h * (tilt * 0.64f + bend * 0.34f)) + wind_off * 0.45f;
    float3 p3 = up_v * (h * (1.0f - bend * 0.32f)) + dir_xz * (h * (tilt + bend * 0.76f)) + wind_off;

    float omt = 1.0f - t;
    float3 pos_loc = (omt * omt * omt) * p0 + (3.0f * omt * omt * t) * p1
                   + (3.0f * omt * t * t) * p2 + (t * t * t) * p3;
    float3 tang = normalize((3.0f * omt * omt) * (p1 - p0) + (6.0f * omt * t) * (p2 - p1) + (3.0f * t * t) * (p3 - p2));

    float3 center_wp = root + pos_loc;
    float dist_cam = length(u.camera_pos_exp.xyz - center_wp);
    float tapered_w = w0 * pow(saturate(1.0f - t), 1.30f);
    float px_floor = is_tip ? 0.0f : (dist_cam * (u.sky_up_tanfov.w * (2.0f / 1080.0f)) * 1.10f);
    float eff_w = max(tapered_w, px_floor);
    out_cov = is_tip ? 0.35f : saturate(tapered_w / max(eff_w, 1e-6f));
    out_wp = center_wp + side_v * (side * eff_w);

    float3 blade_n = normalize(cross(side_v, tang));
    if (dot(blade_n, normalize(u.camera_pos_exp.xyz - out_wp)) < 0.0f) blade_n = -blade_n;
    blade_n = normalize(blade_n + side_v * (side * 0.42f));
    out_n = normalize(lerp(b.gnorm_bend.xyz, blade_n, smoothstep(0.0f, 0.42f, t)));
    out_side = side; out_t = t;
}

public struct FGrassVSOut {
    public float4 pos : SV_Position;
    public float3 wp : TEXCOORD0, wn : TEXCOORD1, root_alb : TEXCOORD2;
    public float4 uv_td : TEXCOORD3, lclip : TEXCOORD4;
    public float  cov : TEXCOORD5;
};

[shader("vertex")]
public FGrassVSOut vs_forest_grass(
    uint vid : SV_VertexID, uint iid : SV_InstanceID,
    ConstantBuffer<ForestUniforms> u, ConstantBuffer<uint4> tier_cfg,
    StructuredBuffer<ForestGrassBlade> blades
) {
    uint tier = tier_cfg.x, stride = tier_cfg.y;
    ForestGrassBlade b = blades[tier * stride + iid];
    float3 wp, wn; float s, t, cov;
    fu_eval_bezier(b, vid, tier, u, wp, wn, s, t, cov);
    FGrassVSOut o = {
        mul(u.view_proj, float4(wp, 1.0f)), wp, wn, b.root_alb_width.rgb,
        float4(s, t, b.yaw_tilt_tint_dry.z, b.yaw_tilt_tint_dry.w),
        mul(u.light_view_proj, float4(wp, 1.0f)), cov
    };
    return o;
}

[shader("fragment")]
public float4 fs_forest_grass(
    FGrassVSOut i, uniform ForestUniforms u,
    Texture2D<float> shdTex, SamplerState shdSamp
) : SV_Target {
    float u_lat = i.uv_td.x, v = saturate(i.uv_td.y);
    uint prof_id = uint(floor(max(i.uv_td.z, 0.0f)));
    float tint = saturate((i.uv_td.z - float(prof_id)) / 0.95f);
    float clump_d = saturate(floor(max(i.uv_td.w, 0.0f)) / 15.0f);
    float dry = saturate((i.uv_td.w - floor(max(i.uv_td.w, 0.0f))) / 0.95f);
    float cov = saturate(i.cov);

    float3 base_g = (prof_id == 1u) ? lerp(float3(0.011f, 0.036f, 0.008f), float3(0.018f, 0.048f, 0.011f), tint)
                                    : lerp(float3(0.015f, 0.040f, 0.009f), float3(0.028f, 0.056f, 0.013f), tint);
    float3 tip_g  = (prof_id == 1u) ? lerp(float3(0.034f, 0.078f, 0.014f), float3(0.062f, 0.104f, 0.019f), tint)
                                    : lerp(float3(0.050f, 0.098f, 0.016f), float3(0.102f, 0.130f, 0.022f), tint);
    float3 dry_straw = (prof_id == 2u) ? float3(0.220f, 0.160f, 0.042f) : float3(0.155f, 0.115f, 0.034f);
    float dry_mix = (prof_id == 2u) ? smoothstep(0.22f, 0.85f, v) * 0.92f : smoothstep(0.65f, 1.0f, v) * dry * 0.54f;
    float3 blade_alb = lerp(lerp(base_g, tip_g, smoothstep(0.10f, 0.86f, v)), dry_straw, dry_mix);
    blade_alb *= lerp(0.84f, 1.08f, smoothstep(0.0f, 0.75f, abs(u_lat)));
    float3 alb = lerp(i.root_alb, blade_alb, smoothstep(0.0f, 0.34f, v));

    float3 N = normalize(i.wn), V = normalize(u.camera_pos_exp.xyz - i.wp), L = normalize(u.light_dir_sun.xyz);
    float rough = clamp(lerp(0.66f, (prof_id == 1u) ? 0.54f : 0.48f, v) + (1.0f - cov) * 0.28f, 0.44f, 0.94f);
    float shd = sample_shadow_pcf(shdTex, shdSamp, i.lclip, 0.0014f, i.pos.xy, 0.16f);
    float shd_eff = lerp(0.08f, 1.0f, shd);
    float NoL = saturate(dot(N, L) * 0.76f + 0.24f);

    // Inner Clump AO + vertical root AO
    float root_ao = lerp(0.28f, 1.0f, smoothstep(0.0f, 0.56f, v));
    float inner_clump_ao = lerp(0.44f, 1.0f, smoothstep(0.06f, 0.78f, clump_d + v * 0.35f));
    float total_ao = root_ao * inner_clump_ao;

    float3 sun_col = u.light_col_amb.rgb * u.light_dir_sun.w;
    float backlit = pow(saturate(dot(V, -(L + N * 0.22f))), 4.4f);
    float3 sss_tint = (prof_id == 2u) ? float3(0.36f, 0.26f, 0.05f) : lerp(float3(0.16f, 0.25f, 0.028f), float3(0.28f, 0.22f, 0.04f), dry);
    float3 sss = sss_tint * (smoothstep(0.18f, 0.92f, v) * (0.08f + 1.05f * backlit) * lerp(0.45f, 1.0f, cov)) * sun_col * shd_eff;
    float3 spec = eval_ggx_spec(N, V, L, rough, sun_col) * shd * cov * cov * 0.36f;
    float3 sky_amb = lerp(float3(0.048f, 0.068f, 0.058f), float3(0.130f, 0.190f, 0.260f), N.y * 0.5f + 0.5f) * u.light_col_amb.w;
    float3 col = (alb * (sun_col * NoL * shd_eff * (1.0f / FU_PI) + sky_amb) + sss + spec) * total_ao;
    return float4(agx_tonemap(apply_forest_atmosphere(col, i.wp, u.camera_pos_exp.xyz, L, u.wind_fog_cfg.w), u.camera_pos_exp.w), 1.0f);
}

// =============================================================================
// LAYER 3: BIOME ONDA 3C 8-SPECIES BOTANICAL PROPS (Direct biome_props_shading)
// =============================================================================
static void fu_eval_prop_vertex(PropVertex v, ForestPropInstance inst, ForestUniforms u, out float3 out_wp, out float3 out_n) {
    float3 up_v = normalize(inst.gnorm_yaw.xyz);
    float yaw = inst.gnorm_yaw.w;
    float3 fwd_raw = float3(cos(yaw), 0.0f, sin(yaw));
    float3 rgt = normalize(cross(up_v, fwd_raw));
    float3 fwd = cross(rgt, up_v);

    float sc = inst.pos_scale.w;
    float3 lp = v.pos_wind.xyz * sc;
    float3 wp_loc = rgt * lp.x + up_v * lp.y + fwd * lp.z;

    float w_wt = v.pos_wind.w;
    if (w_wt > 0.001f) {
        float time = u.camera_fwd_time.w;
        float2 wdir = normalize(u.wind_fog_cfg.xy + float2(1e-4f, 0.0f));
        float phase = dot(inst.pos_scale.xz, wdir) * 0.85f + time * 1.45f + inst.arch_var_wet.w * 6.28f;
        float sway = (sin(phase) * 0.65f + 0.35f + sin(time * 3.8f + lp.x * 8.0f + lp.z * 7.0f) * 0.22f)
                   * u.wind_fog_cfg.z * w_wt * sc * 0.12f;
        wp_loc += float3(wdir.x * sway, -abs(sway) * 0.20f, wdir.y * sway);
    }
    out_wp = inst.pos_scale.xyz + wp_loc;
    out_n  = normalize(rgt * v.norm_ao.x + up_v * v.norm_ao.y + fwd * v.norm_ao.z);
}

[shader("vertex")]
public float4 vs_forest_prop_shadow(
    uint vid : SV_VertexID, uint iid : SV_InstanceID, uniform ForestUniforms u,
    StructuredBuffer<PropVertex> verts, StructuredBuffer<ForestPropInstance> insts
) : SV_Position {
    float3 wp, wn;
    fu_eval_prop_vertex(verts[vid], insts[iid], u, wp, wn);
    return mul(u.light_view_proj, float4(wp, 1.0f));
}

public struct FPropVSOut {
    public float4 pos : SV_Position;
    public float3 wp : TEXCOORD0, wn : TEXCOORD1, root_alb : TEXCOORD2;
    public float4 part_uv : TEXCOORD3, lclip : TEXCOORD4, meta : TEXCOORD5;
};

[shader("vertex")]
public FPropVSOut vs_forest_prop(
    uint vid : SV_VertexID, uint iid : SV_InstanceID, uniform ForestUniforms u,
    StructuredBuffer<PropVertex> verts, StructuredBuffer<ForestPropInstance> insts
) {
    PropVertex v = verts[vid]; ForestPropInstance inst = insts[iid];
    float3 wp, wn;
    fu_eval_prop_vertex(v, inst, u, wp, wn);
    FPropVSOut o = {
        mul(u.view_proj, float4(wp, 1.0f)), wp, wn, inst.root_alb_tint.rgb,
        v.part_uv, mul(u.light_view_proj, float4(wp, 1.0f)),
        float4(inst.arch_var_wet.x, v.norm_ao.w, inst.root_alb_tint.w, saturate(v.pos_wind.y * 3.0f))
    };
    return o;
}

[shader("fragment")]
public float4 fs_forest_prop(
    FPropVSOut i, uniform ForestUniforms u,
    Texture2D<float> shdTex, SamplerState shdSamp,
    Texture2D<float4> bark_t0, Texture2D<float4> bark_t1,
    Texture2D<float4> gran_t0, Texture2D<float4> gran_t1,
    Texture2D<float4> moss_t0, Texture2D<float4> moss_t1,
    SamplerState repSamp
) : SV_Target {
    uint arch = uint(i.meta.x + 0.5f);
    float dist = length(u.camera_pos_exp.xyz - i.wp);
    float d_start = (arch <= 1u || arch >= 6u) ? 34.0f : 18.0f;
    float d_end   = (arch <= 1u || arch >= 6u) ? 46.0f : 26.0f;
    float fade = 1.0f - smoothstep(d_start, d_end, dist);
    if (fade < 0.999f && fade <= fr_ign(i.pos.xy)) discard;

    float3 N_geo = normalize(i.wn), V = normalize(u.camera_pos_exp.xyz - i.wp), L = normalize(u.light_dir_sun.xyz);
    if (arch < 4u && dot(N_geo, V) < 0.0f) N_geo = -N_geo;

    PropShadeResult sr = eval_prop_surface(arch, i.wp, N_geo, V, i.root_alb,
                                           i.part_uv, i.meta.z, i.meta.w, 42u,
                                           bark_t0, bark_t1, gran_t0, gran_t1, moss_t0, moss_t1, repSamp);
    // Deepen woodland dampness, micro-fracture contrast & moss on granite boulders
    if (arch == 7u) {
        float rock_m = fr_vnoise(i.wp.xz * 7.5f + i.wp.y * 5.0f) * 0.6f + fr_vnoise(i.wp.xz * 22.0f + i.wp.y * 16.0f) * 0.4f;
        sr.albedo *= lerp(0.42f, 0.76f, rock_m);
        sr.roughness = clamp(sr.roughness + 0.08f, 0.54f, 0.96f);
    }
    float3 N = sr.normal_w;
    float ao = saturate(i.meta.y * sr.ao_mult);
    float shd = sample_shadow_pcf(shdTex, shdSamp, i.lclip, 0.0014f, i.pos.xy, 0.18f);
    float shd_eff = lerp(0.10f, 1.0f, shd);
    float NoL = saturate(dot(N, L) * 0.82f + 0.18f);

    float3 sun_col = u.light_col_amb.rgb * u.light_dir_sun.w;
    float3 spec = eval_ggx_spec(N, V, L, sr.roughness, sun_col) * shd * 0.45f;
    float sss_v = pow(saturate(dot(V, -(L + N * 0.28f))), 3.4f) * 0.80f + 0.20f;
    float3 sky_amb = lerp(float3(0.055f, 0.075f, 0.068f), float3(0.145f, 0.205f, 0.275f), N.y * 0.5f + 0.5f) * u.light_col_amb.w;
    float3 col = (sr.albedo * (sun_col * NoL * shd_eff * (1.0f / FU_PI) + sky_amb) + spec + sr.sss_col * sss_v * sun_col * shd_eff + sr.sheen_col * shd_eff) * ao;
    return float4(agx_tonemap(apply_forest_atmosphere(col, i.wp, u.camera_pos_exp.xyz, L, u.wind_fog_cfg.w), u.camera_pos_exp.w), 1.0f);
}

// =============================================================================
// LAYER 3B: V-FOLDED 3D LOOSE FALLEN LEAVES (18 verts = 6 tris, 0 alpha cards!)
// =============================================================================
public struct FLeafVSOut {
    public float4 pos : SV_Position;
    public float3 wp : TEXCOORD0, wn : TEXCOORD1;
    public float4 lclip : TEXCOORD2, uv_seed : TEXCOORD3;
};

[shader("vertex")]
public FLeafVSOut vs_forest_loose_leaf(
    uint vid : SV_VertexID, uint iid : SV_InstanceID,
    uniform ForestUniforms u, StructuredBuffer<ForestLooseLeaf> leaves
) {
    static const float3 kPts[7] = {
        float3( 0.00f,  0.002f, -0.52f), float3(-0.36f,  0.065f, -0.06f), float3( 0.00f, -0.015f, -0.02f),
        float3( 0.36f,  0.065f, -0.06f), float3(-0.26f,  0.080f,  0.28f), float3( 0.26f,  0.080f,  0.28f),
        float3( 0.00f,  0.040f,  0.56f)
    };
    static const float2 kUVs[7] = {
        float2(0.0f, 0.0f), float2(-1.0f, 0.42f), float2(0.0f, 0.45f), float2(1.0f, 0.42f),
        float2(-0.8f, 0.78f), float2(0.8f, 0.78f), float2(0.0f, 1.0f)
    };
    static const uint kIdx[18] = { 0u,1u,2u, 0u,2u,3u, 1u,4u,2u, 2u,5u,3u, 4u,6u,2u, 2u,6u,5u };
    ForestLooseLeaf lf = leaves[iid];
    uint vi = kIdx[min(vid, 17u)];
    float3 lp = kPts[vi] * lf.rot_size_seed.z;
    float2 luv = kUVs[vi];
    float3 ln = normalize(float3(-sign(luv.x) * 0.26f, 1.0f, -0.10f));

    float cy = cos(lf.pos_yaw.w), sy = sin(lf.pos_yaw.w);
    float cp = cos(lf.rot_size_seed.x), sp = sin(lf.rot_size_seed.x);
    float cr = cos(lf.rot_size_seed.y), sr = sin(lf.rot_size_seed.y);
    float3 r1 = float3(lp.x * cr - lp.y * sr, lp.x * sr + lp.y * cr, lp.z);
    float3 r2 = float3(r1.x, r1.y * cp - r1.z * sp, r1.y * sp + r1.z * cp);
    float3 wp = lf.pos_yaw.xyz + float3(r2.x * cy + r2.z * sy, r2.y, -r2.x * sy + r2.z * cy);

    float3 n1 = float3(ln.x * cr - ln.y * sr, ln.x * sr + ln.y * cr, ln.z);
    float3 n2 = float3(n1.x, n1.y * cp - n1.z * sp, n1.y * sp + n1.z * cp);
    float3 wn = normalize(float3(n2.x * cy + n2.z * sy, n2.y, -n2.x * sy + n2.z * cy));

    FLeafVSOut o = { mul(u.view_proj, float4(wp, 1.0f)), wp, wn, mul(u.light_view_proj, float4(wp, 1.0f)), float4(luv, lf.rot_size_seed.w, 0.0f) };
    return o;
}

[shader("fragment")]
public float4 fs_forest_loose_leaf(FLeafVSOut i, uniform ForestUniforms u, Texture2D<float> shdTex, SamplerState shdSamp) : SV_Target {
    float3 N = normalize(i.wn), V = normalize(u.camera_pos_exp.xyz - i.wp), L = normalize(u.light_dir_sun.xyz);
    if (dot(N, V) < 0.0f) N = -N;
    float cseed = i.uv_seed.z;
    float2 luv = i.uv_seed.xy;
    float midrib = 1.0f - smoothstep(0.0f, 0.16f, abs(luv.x));
    float mottle = fr_vnoise(i.wp.xz * 28.0f + luv * 4.0f);
    float3 c_umber = float3(0.048f, 0.024f, 0.011f);
    float3 c_chest = float3(0.118f, 0.052f, 0.017f);
    float3 c_ochre = float3(0.185f, 0.095f, 0.025f);
    float3 alb = (cseed < 0.5f) ? lerp(c_umber, c_chest, cseed * 2.0f) : lerp(c_chest, c_ochre, (cseed - 0.5f) * 2.0f);
    alb *= lerp(1.0f, 0.68f, midrib) * lerp(0.84f, 1.12f, mottle);

    float shd = sample_shadow_pcf(shdTex, shdSamp, i.lclip, 0.0012f, i.pos.xy, 0.14f);
    float shd_eff = lerp(0.08f, 1.0f, shd);
    float NoL = saturate(dot(N, L) * 0.80f + 0.20f);
    float3 sun_col = u.light_col_amb.rgb * u.light_dir_sun.w;
    float3 spec = eval_ggx_spec(N, V, L, clamp(lerp(0.82f, 0.62f, cseed), 0.55f, 0.88f), sun_col) * shd * 0.40f;
    float3 sky_amb = lerp(float3(0.050f, 0.068f, 0.060f), float3(0.130f, 0.190f, 0.260f), N.y * 0.5f + 0.5f) * u.light_col_amb.w;
    float3 col = alb * (sun_col * NoL * shd_eff * (1.0f / FU_PI) + sky_amb) + spec;
    return float4(agx_tonemap(apply_forest_atmosphere(col, i.wp, u.camera_pos_exp.xyz, L, u.wind_fog_cfg.w), u.camera_pos_exp.w), 1.0f);
}
