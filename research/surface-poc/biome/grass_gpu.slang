// Bob Procedural Biome Generation — Layer 2 (W3B): 0->200m Anti-Pop-In Grass + GPU Interaction
// World-space grid anchoring (0 swimming), 3-cascade 0->170m stochastic reach, Ghost of Tsushima
// continuous blade widening, elastic footstep/gust bending, and F_v3 far ground color+wind match.
// Targets: Metal MSL (macOS), Vulkan SPIR-V, D3D12 HLSL SM 6.0 (Windows). MIT/Apache-2.0.

module grass_gpu;

import biome_field;
import ground_interaction;
import moss_r3_bridge;
import surface_lod;

public static const float GG_PI  = 3.14159265358979323846f;
public static const float GG_TAU = 6.28318530717958647692f;

public struct GrassFrameUniforms {
    public float4x4 view_proj, light_view_proj;
    public float4   camera_pos_exp, camera_fwd_time, light_dir_sun, light_col_amb;
    public float4   clip_origin_span, near_origin_span, far_origin_span;
    public float4   player_pos_imp;   // xyz = player/focus pos, w = impulse_count
    public float4   sky_right_aspect, sky_up_tanfov;
    public uint4    grid_cfg;         // x = unused, y = unused, z = max_per_tier, w = seed
    public float4   wind_fog_cfg;     // xy = wind_dir, z = wind_str, w = fog_density
    public float4   frustum_planes[4];
};

public struct GrassCascadeParams {
    public int4   base_cell_dims;     // xy = snapped world cell origin, zw = grid_w, grid_h
    public float4 cell_dist_tier;     // x = cell_m, y = min_dist, z = max_dist, w = tier_id (0/1/2)
};

public struct GrassBladeInstance { public float4 pos_height, root_alb_width, gnorm_bend, yaw_tilt_tint_dry; };
public struct DrawIndirectArgs { public uint vertexCount, instanceCount, vertexStart, baseInstance; };
static uint gg_pcg(uint v) { uint s = v * 747796405u + 2891336453u; uint w = ((s >> ((s >> 28u) + 4u)) ^ s) * 277803737u; return (w >> 22u) ^ w; }

static float2 gg_hash22(int2 p, uint seed) {
    uint h1 = gg_pcg(asuint(p.x) ^ gg_pcg(asuint(p.y) ^ (seed * 0x9E3779B9u)));
    return float2(h1 & 0x00FFFFFFu, gg_pcg(h1 ^ 0x85EBCA6Bu) & 0x00FFFFFFu) * (1.0f / 16777216.0f);
}
static float gg_hash21(int2 p, uint seed) {
    return float(gg_pcg(asuint(p.x) ^ gg_pcg(asuint(p.y) ^ (seed * 0xC2B2AE35u))) & 0x00FFFFFFu) * (1.0f / 16777216.0f);
}
struct VoronoiClump { float2 center_xz; float dist_norm, height_scale, tint, lean_yaw, dryness, tuft_active; };
static VoronoiClump gg_eval_voronoi_clump(float2 world_xz, float clump_size_m, uint seed) {
    float2 q = world_xz / max(clump_size_m, 0.05f), f = frac(q), best_pt = float2(0.5f, 0.5f);
    int2 base = int2(floor(q)), best_cell = base; float best_d2 = 1e9f;
    for (int dy = -1; dy <= 1; ++dy) for (int dx = -1; dx <= 1; ++dx) {
        int2 cell = base + int2(dx, dy);
        float2 pt = float2(float(dx), float(dy)) + lerp(float2(0.14f), float2(0.86f), gg_hash22(cell, seed ^ 0x517CC1B7u));
        float d2 = dot(f - pt, f - pt);
        if (d2 < best_d2) { best_d2 = d2; best_cell = cell; best_pt = pt; }
    }
    float2 r1 = gg_hash22(best_cell, seed ^ 0x9E3779B9u), r2 = gg_hash22(best_cell, seed ^ 0x27D4EB2Fu);
    VoronoiClump c = { (float2(base) + best_pt) * clump_size_m, saturate(sqrt(best_d2) * 1.45f),
                       lerp(0.54f, 1.38f, r1.x), r1.y, r2.x * GG_TAU, r2.y, gg_hash21(best_cell, seed ^ 0xDEAD1234u) };
    return c;
}
static float gg_sample_shadow_pcf(Texture2D<float> smap, SamplerState ssamp, float4 lclip, float bias) {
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

static void gg_eval_bezier_vertex(
    GrassBladeInstance b, uint vid, uint tier_id, GrassFrameUniforms u,
    StructuredBuffer<InteractionImpulse> impulses,
    out float3 out_wp, out float3 out_n, out float out_side, out float out_t, out float out_cov
) {
    uint total_v = (tier_id == 0u) ? 11u : ((tier_id == 1u) ? 5u : 3u);
    uint segs = (total_v - 1u) / 2u;
    bool is_tip = (vid == total_v - 1u);
    float t = is_tip ? 1.0f : (float(vid / 2u) / float(segs));
    float side = is_tip ? 0.0f : ((vid & 1u) == 0u ? -1.0f : 1.0f);

    float3 root = b.pos_height.xyz;
    float h = b.pos_height.w, w0 = b.root_alb_width.w, yaw = b.yaw_tilt_tint_dry.x;
    float tilt = b.yaw_tilt_tint_dry.y, bend = b.gnorm_bend.w;
    float3 dir_xz = float3(cos(yaw), 0.0f, sin(yaw));
    float3 side_raw = float3(-dir_xz.z, 0.0f, dir_xz.x);
    float dist_root = length(u.camera_pos_exp.xyz - root);
    // Rule 3: slight view-space horizontal alignment at far range so 120m blades never vanish edge-on
    float3 cam_r_xz = normalize(float3(u.sky_right_aspect.x, 0.0f, u.sky_right_aspect.z) + float3(1e-4f, 0.0f, 0.0f));
    float3 side_v = normalize(lerp(side_raw, cam_r_xz * (dot(side_raw, cam_r_xz) >= 0.0f ? 1.0f : -1.0f),
                                   smoothstep(35.0f, 85.0f, dist_root) * 0.62f));
    float3 up_v = normalize(lerp(float3(0.0f, 1.0f, 0.0f), b.gnorm_bend.xyz, 0.30f));

    float time = u.camera_fwd_time.w;
    float2 wdir = normalize(u.wind_fog_cfg.xy + float2(1e-4f, 0.0f));
    float w_wave = sin(dot(root.xz, wdir) * 0.62f + time * 1.55f) * 0.65f + 0.35f
                 + sin(time * 4.3f + root.x * 5.7f + root.z * 6.3f) * 0.25f;
    float3 wind_off = float3(wdir.x, -0.20f, wdir.y) * (w_wave * u.wind_fog_cfg.z * h * 0.36f);

    // GPU Interaction: elastic bending from active footsteps/body/gusts + 2-4s persistent trail
    uint imp_cnt = uint(u.player_pos_imp.w + 0.5f);
    float3 imp_bend = (imp_cnt > 0u && dist_root < 30.0f) ? gi_eval_foliage_bend(root, 0.85f, impulses, imp_cnt) : float3(0.0f);

    float3 p0 = float3(0.0f);
    float3 p1 = up_v * (h * 0.42f) + dir_xz * (h * tilt * 0.22f) + imp_bend * (h * 0.25f);
    float3 p2 = up_v * (h * 0.80f) + dir_xz * (h * (tilt * 0.64f + bend * 0.34f)) + wind_off * 0.45f + imp_bend * (h * 0.72f);
    float3 p3 = up_v * (h * (1.0f - bend * 0.32f)) + dir_xz * (h * (tilt + bend * 0.76f)) + wind_off + imp_bend * (h * 1.15f);

    float omt = 1.0f - t;
    float3 pos_loc = (omt * omt * omt) * p0 + (3.0f * omt * omt * t) * p1 + (3.0f * omt * t * t) * p2 + (t * t * t) * p3;
    float3 tang = normalize((3.0f * omt * omt) * (p1 - p0) + (6.0f * omt * t) * (p2 - p1) + (3.0f * t * t) * (p3 - p2));

    float3 center_wp = root + pos_loc;
    float dist_cam = length(u.camera_pos_exp.xyz - center_wp);
    float tapered_w = w0 * pow(saturate(1.0f - t), (tier_id == 2u) ? 0.95f : 1.35f);
    float px_mult = (tier_id == 2u) ? 1.45f : 1.15f;
    float px_floor = is_tip ? 0.0f : (dist_cam * (u.sky_up_tanfov.w * (2.0f / 1080.0f)) * px_mult);
    float eff_w = max(tapered_w, px_floor);
    out_cov = is_tip ? 0.35f : saturate(tapered_w / max(eff_w, 1e-6f));
    out_wp = center_wp + side_v * (side * eff_w);

    float3 blade_n = normalize(cross(side_v, tang));
    if (dot(blade_n, normalize(u.camera_pos_exp.xyz - out_wp)) < 0.0f) blade_n = -blade_n;
    blade_n = normalize(blade_n + side_v * (side * 0.45f));
    out_n = normalize(lerp(b.gnorm_bend.xyz, blade_n, smoothstep(0.0f, 0.42f, t)));
    out_side = side; out_t = t;
}

[shader("compute")] [numthreads(3, 1, 1)]
public void cs_clear_indirect(uint3 tid : SV_DispatchThreadID, RWStructuredBuffer<DrawIndirectArgs> args) {
    if (tid.x >= 3u) return;
    static const uint kVerts[3] = { 11u, 5u, 3u };
    DrawIndirectArgs a = { kVerts[tid.x], 0u, 0u, 0u };
    args[tid.x] = a;
}

[shader("compute")] [numthreads(8, 8, 1)]
public void cs_scatter_grass(
    uint3 tid : SV_DispatchThreadID,
    ConstantBuffer<GrassFrameUniforms> u,
    ConstantBuffer<GrassCascadeParams> cc,
    Texture2D<float4> clip_tex0, Texture2D<float4> clip_tex1,
    Texture2D<float4> far_tex0,  Texture2D<float4> far_tex1,
    SamplerState lin_samp,
    RWStructuredBuffer<GrassBladeInstance> out_instances,
    RWStructuredBuffer<DrawIndirectArgs> io_args
) {
    if (tid.x >= uint(cc.base_cell_dims.z) || tid.y >= uint(cc.base_cell_dims.w)) return;
    uint seed = u.grid_cfg.w;
    // Rule 1: World-Space Grid Anchoring (0 swimming) — overlapping jitter kills grid FFT peaks!
    int2 world_cell = cc.base_cell_dims.xy + int2(int(tid.x), int(tid.y));
    float2 jit = gg_hash22(world_cell, seed ^ 0x13579BDFu) * 2.10f - 0.55f;
    float2 world_xz = (float2(world_cell) + jit) * cc.cell_dist_tier.x;

    float2 uv_clip = (world_xz - u.clip_origin_span.xy) * u.clip_origin_span.w;
    float2 uv_far  = (world_xz - u.far_origin_span.xy)  * u.far_origin_span.w;
    if (uv_far.x < 0.01f || uv_far.x > 0.99f || uv_far.y < 0.01f || uv_far.y > 0.99f) return;

    bool in_clip = (uv_clip.x > 0.02f && uv_clip.x < 0.98f && uv_clip.y > 0.02f && uv_clip.y < 0.98f);
    float f_min = 0.0f;
    SurfaceClipmapSample surf;
    if (in_clip) {
        float duv = 0.007f * u.clip_origin_span.w;
        f_min = min(clip_tex1.SampleLevel(lin_samp, uv_clip, 0.0f).a, min(
            min(clip_tex1.SampleLevel(lin_samp, uv_clip + float2(duv, 0.0f), 0.0f).a, clip_tex1.SampleLevel(lin_samp, uv_clip - float2(duv, 0.0f), 0.0f).a),
            min(clip_tex1.SampleLevel(lin_samp, uv_clip + float2(0.0f, duv), 0.0f).a, clip_tex1.SampleLevel(lin_samp, uv_clip - float2(0.0f, duv), 0.0f).a)));
        if (f_min < 0.24f) return; // HARD RULE: 0 blades on stone tops
        surf = sample_surface_clipmap(clip_tex0, clip_tex1, lin_samp, world_xz, u.clip_origin_span.xy, u.clip_origin_span.w, seed);
    } else {
        f_min = far_tex1.SampleLevel(lin_samp, uv_far, 0.0f).a;
        if (f_min < 0.28f) return;
        surf = sample_surface_clipmap(far_tex0, far_tex1, lin_samp, world_xz, u.far_origin_span.xy, u.far_origin_span.w, seed);
    }

    float3 root_pos = float3(world_xz.x, surf.height - 0.005f, world_xz.y);
    float dist = length(root_pos - u.camera_pos_exp.xyz); uint tier = uint(cc.cell_dist_tier.w + 0.5f);
    float h_lod = gg_hash21(world_cell, seed ^ 0x91E10DA5u);
    float d_min = (tier == 0u) ? 0.25f : (cc.cell_dist_tier.y + (h_lod - 0.5f) * (tier == 1u ? 3.5f : 9.0f));
    float d_max = (tier == 2u) ? (135.0f + h_lod * 35.0f) : (cc.cell_dist_tier.z + (h_lod - 0.5f) * (tier == 0u ? 3.5f : 9.0f));
    if (dist < d_min || dist > d_max) return;
    for (int p = 0; p < 4; ++p) if (dot(u.frustum_planes[p].xyz, root_pos) + u.frustum_planes[p].w < -0.55f) return;
    float on_trail = eval_biome_path_fast(world_xz, seed);
    if (on_trail > 0.30f && dist > 9.0f) return;
    VoronoiClump clump = gg_eval_voronoi_clump(world_xz, lerp(0.38f, 0.22f, on_trail), seed);
    if (on_trail > 0.40f && clump.tuft_active > 0.45f) return;
    if (tier == 0u) {
        float shoulder_band = smoothstep(0.05f, 0.38f, 1.0f - on_trail) * smoothstep(0.02f, 0.55f, on_trail + 0.22f);
        if (shoulder_band > 0.25f && bf_fbm2(world_xz * 0.75f + float2(2.3f, -4.1f), seed ^ 0x7E57C1EAu) < 0.46f) return;
    }
    float clump_mask = (tier >= 1u) ? lerp(0.62f, 1.0f, 1.0f - clump.dist_norm) : (1.0f - smoothstep(0.46f, 0.98f, clump.dist_norm));
    if (clump_mask < 0.12f) return;
    float meadow_n = bf_fbm2(world_xz * 0.14f + float2(-2.1f, 4.3f), seed ^ 0x3377AAu);
    float keep_prob = smoothstep(0.24f, 0.72f, f_min) * lerp(0.55f, 1.0f, clump_mask);
    if (tier == 0u)      keep_prob *= lerp(1.0f, 0.84f, saturate(dist / 18.0f));
    else if (tier == 1u) keep_prob *= lerp(0.96f, 0.74f, saturate((dist - 16.0f) / 40.0f)) * lerp(0.68f, 1.15f, meadow_n);
    else                 keep_prob *= lerp(0.92f, 0.62f, saturate((dist - 48.0f) / 120.0f)) * lerp(0.62f, 1.20f, meadow_n);
    if (gg_hash21(world_cell, seed ^ 0xA5A55A5Au) > keep_prob) return;
    bool is_crevice = (tier == 0u && on_trail > 0.35f && dist < 8.5f && in_clip);
    uint burst_n = is_crevice ? 4u : 1u;
    float far_scale = (tier == 2u) ? smoothstep(d_max, d_max - 22.0f, dist) : 1.0f;
    if (far_scale < 0.06f) return;
    float w_mult = (tier == 0u) ? lerp(1.00f, 1.85f, saturate(dist / 18.0f))
                 : ((tier == 1u) ? lerp(3.55f, 6.10f, saturate((dist - 16.0f) / 40.0f))
                                 : lerp(9.00f, 14.20f, saturate((dist - 48.0f) / 115.0f)));
    float h_tier = (tier == 0u) ? 1.00f : ((tier == 1u) ? 1.16f : 1.44f);

    for (uint b = 0u; b < burst_n; ++b) {
        float2 rnd_b = gg_hash22(world_cell + int2(int(b) * 17, int(b) * 31), seed ^ 0xF00DCAFEu);
        float2 sub_xz = world_xz + (is_crevice ? ((rnd_b - 0.5f) * 0.024f) : float2(0.0f));
        if (is_crevice && b > 0u) {
            if (clip_tex1.SampleLevel(lin_samp, saturate((sub_xz - u.clip_origin_span.xy) * u.clip_origin_span.w), 0.0f).a < 0.24f) continue;
        }
        float2 from_c = sub_xz - clump.center_xz;
        float radial_yaw = (dot(from_c, from_c) > 1e-6f) ? atan2(from_c.y, from_c.x) : clump.lean_yaw;
        float yaw = lerp(clump.lean_yaw, radial_yaw, is_crevice ? 0.80f : 0.68f) + (rnd_b.x - 0.5f) * (is_crevice ? 2.2f : 1.05f);
        // 3 botanical grass profiles in one compute: (0) 65% fine curved, (1) 22% broad low forest leaf, (2) 13% tall dry golden stalk
        float prof_r = gg_hash21(world_cell + int2(int(b) * 29, int(b) * 13), seed ^ 0xB1AD33u);
        uint prof_id = (prof_r < 0.65f) ? 0u : ((prof_r < 0.87f) ? 1u : 2u);
        if (prof_id == 1u && surf.moisture < 0.34f) prof_id = 0u;
        float h_prof = (prof_id == 1u) ? 0.72f : ((prof_id == 2u) ? 1.24f : 1.00f);
        float w_prof = (prof_id == 1u) ? 2.05f : ((prof_id == 2u) ? 0.78f : 1.00f);
        float height_m = (is_crevice ? lerp(0.065f, 0.175f, rnd_b.y) * lerp(0.75f, 1.12f, clump_mask)
                                     : (0.12f + 0.22f * rnd_b.y) * clump.height_scale * lerp(0.75f, 1.18f, clump_mask))
                         * h_prof * far_scale * h_tier;
        float width_m = lerp(0.0020f, 0.0036f, rnd_b.x) * w_prof * w_mult;
        float tilt = lerp(0.24f, is_crevice ? 0.82f : 0.66f, clump.dist_norm * 0.55f + rnd_b.y * 0.45f) * ((prof_id == 1u) ? 1.15f : 1.0f);
        float bend = lerp(0.26f, 0.72f, rnd_b.x) * (0.72f + 0.48f * tilt) * ((prof_id == 1u) ? 1.28f : ((prof_id == 2u) ? 0.82f : 1.0f));
        float dry_val = (prof_id == 2u) ? lerp(0.88f, 1.0f, rnd_b.y) : ((prof_id == 1u) ? clump.dryness * 0.25f : clump.dryness);
        float packed_tint = float(prof_id) + saturate(clump.tint) * 0.95f;
        float packed_dry  = floor(saturate(clump.dist_norm) * 15.0f) + saturate(dry_val) * 0.95f;

        uint slot = 0u; InterlockedAdd(io_args[tier].instanceCount, 1u, slot);
        if (slot >= u.grid_cfg.z) return;
        GrassBladeInstance inst = { float4(sub_xz.x, root_pos.y, sub_xz.y, height_m), float4(surf.albedo, width_m),
                                    float4(surf.normal, bend), float4(yaw, tilt, packed_tint, packed_dry) };
        out_instances[tier * u.grid_cfg.z + slot] = inst;
    }
}

public struct GrassVSOut {
    public float4 clip_pos : SV_Position;
    public float3 world_pos : TEXCOORD0, normal_w : TEXCOORD1, root_albedo : TEXCOORD2;
    public float4 blade_uv_td : TEXCOORD3, light_clip : TEXCOORD4;
    public float  coverage : TEXCOORD5;
};
[shader("vertex")]
public float4 vs_grass_shadow(uint vid : SV_VertexID, uint iid : SV_InstanceID, ConstantBuffer<GrassFrameUniforms> u,
                              StructuredBuffer<GrassBladeInstance> instances, StructuredBuffer<InteractionImpulse> impulses, uniform uint tier_id) : SV_Position {
    float3 wp, wn; float s, t, cov;
    gg_eval_bezier_vertex(instances[tier_id * u.grid_cfg.z + iid], vid, tier_id, u, impulses, wp, wn, s, t, cov);
    return mul(u.light_view_proj, float4(wp, 1.0f));
}
[shader("vertex")]
public GrassVSOut vs_grass_blade(uint vid : SV_VertexID, uint iid : SV_InstanceID, ConstantBuffer<GrassFrameUniforms> u,
                                 StructuredBuffer<GrassBladeInstance> instances, StructuredBuffer<InteractionImpulse> impulses, uniform uint tier_id) {
    GrassBladeInstance b = instances[tier_id * u.grid_cfg.z + iid];
    float3 wp, wn; float s, t, cov; gg_eval_bezier_vertex(b, vid, tier_id, u, impulses, wp, wn, s, t, cov);
    GrassVSOut o = { mul(u.view_proj, float4(wp, 1.0f)), wp, wn, b.root_alb_width.rgb,
                     float4(s, t, b.yaw_tilt_tint_dry.z, b.yaw_tilt_tint_dry.w), mul(u.light_view_proj, float4(wp, 1.0f)), cov };
    return o;
}

[shader("fragment")]
public float4 fs_grass_blade(GrassVSOut inp, ConstantBuffer<GrassFrameUniforms> u,
                             Texture2D<float> shd_tex, SamplerState shd_samp) : SV_Target0 {
    float u_lat = inp.blade_uv_td.x, v = saturate(inp.blade_uv_td.y);
    uint prof_id = uint(floor(max(inp.blade_uv_td.z, 0.0f)));
    float tint = saturate((inp.blade_uv_td.z - float(prof_id)) / 0.95f);
    float clump_d = saturate(floor(max(inp.blade_uv_td.w, 0.0f)) / 15.0f);
    float dry = saturate((inp.blade_uv_td.w - floor(max(inp.blade_uv_td.w, 0.0f))) / 0.95f);
    float cov = saturate(inp.coverage);
    float dist = length(u.camera_pos_exp.xyz - inp.world_pos);

    // 3-profile botanical palette: (0) fine olive grass, (1) rich damp broad forest leaf, (2) dry golden stalk
    float3 base_g = (prof_id == 1u) ? lerp(float3(0.011f, 0.036f, 0.008f), float3(0.018f, 0.048f, 0.011f), tint)
                                    : lerp(float3(0.015f, 0.040f, 0.009f), float3(0.028f, 0.056f, 0.013f), tint);
    float3 tip_g  = (prof_id == 1u) ? lerp(float3(0.034f, 0.078f, 0.014f), float3(0.062f, 0.104f, 0.019f), tint)
                                    : lerp(float3(0.052f, 0.102f, 0.016f), float3(0.108f, 0.136f, 0.024f), tint);
    float3 dry_straw = (prof_id == 2u) ? float3(0.240f, 0.175f, 0.048f) : float3(0.168f, 0.126f, 0.038f);
    float dry_mix = (prof_id == 2u) ? smoothstep(0.22f, 0.85f, v) * 0.92f : smoothstep(0.65f, 1.0f, v) * dry * 0.56f;
    float3 blade_alb = lerp(lerp(base_g, tip_g, smoothstep(0.10f, 0.86f, v)), dry_straw, dry_mix);
    blade_alb *= lerp(0.84f, 1.08f, smoothstep(0.0f, 0.75f, abs(u_lat)));
    // Rule 3/5: smoothly match far grass color 1:1 to F_v3 distant ground canopy beyond 115m
    float3 far_match = lerp(float3(0.036f, 0.072f, 0.015f), float3(0.068f, 0.098f, 0.022f), tint);
    float3 albedo = lerp(lerp(inp.root_albedo, blade_alb, smoothstep(0.0f, 0.34f, v)), far_match, smoothstep(105.0f, 155.0f, dist) * 0.65f);

    float3 N = normalize(inp.normal_w), V = normalize(u.camera_pos_exp.xyz - inp.world_pos);
    float3 L = normalize(u.light_dir_sun.xyz), H = normalize(V + L);
    float rough = lerp(0.66f, (prof_id == 1u) ? 0.54f : 0.48f, v) + (1.0f - cov) * 0.28f;
    float NdotL = saturate(dot(N, L) * 0.78f + 0.22f), NdotV = max(dot(N, V), 0.06f);
    float shd = lerp(0.42f, 1.0f, gg_sample_shadow_pcf(shd_tex, shd_samp, inp.light_clip, 0.0014f));
    float dapple = eval_biome_sun_fast(inp.world_pos.xz, u.grid_cfg.w);
    float tip_spec_damp = cov * cov * (1.0f - smoothstep(0.62f, 1.0f, v) * 0.72f);
    float3 spec = float3(lod_ggx_specular_h(half(saturate(dot(N, H))), half(NdotV), half(NdotL), half(saturate(dot(V, H))), half(min(rough, 0.96f)), half3(0.030h))) * tip_spec_damp;
    // Directional Backlit SSS: strong luminous glow ONLY when blade is between camera and sun
    float backlit = pow(saturate(dot(V, -(L + N * 0.22f))), 4.8f);
    float sss_mask = smoothstep(0.18f, 0.92f, v) * (0.10f + 1.15f * backlit) * lerp(0.45f, 1.0f, cov);
    float3 sss_tint = (prof_id == 2u) ? float3(0.38f, 0.28f, 0.055f) : lerp(float3(0.16f, 0.25f, 0.028f), float3(0.30f, 0.23f, 0.042f), dry);
    float3 sss_col = sss_tint * (0.85f * sss_mask);

    // Inner Clump AO (darkens dense core of Voronoi tuft) + vertical root AO
    float root_ao = lerp(0.30f, 1.0f, smoothstep(0.0f, 0.56f, v));
    float inner_clump_ao = lerp(0.46f, 1.0f, smoothstep(0.06f, 0.78f, clump_d + v * 0.35f));
    float total_ao = root_ao * inner_clump_ao;
    float3 direct = (albedo * (NdotL / GG_PI) + spec * saturate(dot(N, L)) * 0.48f + sss_col) * (u.light_col_amb.rgb * (u.light_dir_sun.w * dapple * shd)) * total_ao;
    float3 env_d = lerp(float3(0.10f, 0.12f, 0.15f), float3(0.22f, 0.36f, 0.58f), saturate(N.y * 0.5f + 0.5f));
    half3 rad = half3(direct + albedo * env_d * (u.light_col_amb.w * total_ao));
    half fog_t = half(1.0f - exp(-max(dist - 12.0f, 0.0f) * u.wind_fog_cfg.w));
    half3 fog_col = lerp(half3(0.16h, 0.20h, 0.26h), half3(0.92h, 0.60h, 0.28h), pow(saturate(dot(half3(-V), half3(L))), 2.6h));
    return float4(float3(lod_agx_h(lerp(rad, fog_col * half(u.light_dir_sun.w * 0.13f), fog_t) * half(u.camera_pos_exp.w))), 1.0f);
}

public struct GroundVSOut { public float4 clip_pos : SV_Position; public float3 world_pos : TEXCOORD0; public float2 clip_uv : TEXCOORD1; public float4 light_clip : TEXCOORD2; };

static float3 gg_ground_wp(uint vid, GrassFrameUniforms u, Texture2D<float4> h_tex1, SamplerState lin_samp,
                           uint mesh_res, uint is_far, out float2 out_uv) {
    uint qid = vid / 6u, c = vid % 6u;
    static const uint2 kOff[6] = { uint2(0,0), uint2(0,1), uint2(1,0), uint2(1,0), uint2(0,1), uint2(1,1) };
    float4 os = (is_far != 0u) ? u.far_origin_span : u.clip_origin_span;
    out_uv = float2(uint2(qid % mesh_res, qid / mesh_res) + kOff[c]) / float(mesh_res);
    float2 xz = os.xy + out_uv * os.z;
    float bias_y = 0.0f;
    if (is_far != 0u) {
        // Zero-crack continuous skirt: smoothly tuck far mesh slightly beneath near mesh inside clip box
        float2 cuv = (xz - u.clip_origin_span.xy) * u.clip_origin_span.w;
        float inside = smoothstep(0.01f, 0.12f, min(min(cuv.x, 1.0f - cuv.x), min(cuv.y, 1.0f - cuv.y)));
        bias_y = inside * 0.12f + 0.015f;
    }
    return float3(xz.x, h_tex1.SampleLevel(lin_samp, out_uv, 0.0f).r - bias_y, xz.y);
}

[shader("vertex")]
public float4 vs_ground_shadow(uint vid : SV_VertexID, ConstantBuffer<GrassFrameUniforms> u,
                               Texture2D<float4> clip_tex1, SamplerState lin_samp, uniform uint mesh_res) : SV_Position {
    float2 uv; return mul(u.light_view_proj, float4(gg_ground_wp(vid, u, clip_tex1, lin_samp, mesh_res, 0u, uv), 1.0f));
}

[shader("vertex")]
public GroundVSOut vs_ground(uint vid : SV_VertexID, ConstantBuffer<GrassFrameUniforms> u,
                             Texture2D<float4> h_tex1, SamplerState lin_samp, uniform uint mesh_res, uniform uint is_far) {
    float2 uv; float3 wp = gg_ground_wp(vid, u, h_tex1, lin_samp, mesh_res, is_far, uv);
    GroundVSOut o = { mul(u.view_proj, float4(wp, 1.0f)), wp, uv, mul(u.light_view_proj, float4(wp, 1.0f)) };
    return o;
}

[shader("fragment")]
public float4 fs_ground(
    GroundVSOut inp, ConstantBuffer<GrassFrameUniforms> u,
    Texture2D<float4> clip_tex0, Texture2D<float4> clip_tex1,
    Texture2D<float4> near_tex0, Texture2D<float4> near_tex1,
    Texture2D<float4> far_tex0,  Texture2D<float4> far_tex1,
    Texture2D<float> shd_tex, SamplerState aniso_samp, SamplerState shd_samp
) : SV_Target0 {
    float2 fuv = saturate((inp.world_pos.xz - u.far_origin_span.xy) * u.far_origin_span.w);
    float2 cuv = (inp.world_pos.xz - u.clip_origin_span.xy) * u.clip_origin_span.w;
    float2 nuv = (inp.world_pos.xz - u.near_origin_span.xy) * u.near_origin_span.w;
    float w_c = smoothstep(0.02f, 0.12f, min(min(cuv.x, 1.0f - cuv.x), min(cuv.y, 1.0f - cuv.y)));
    float w_n = smoothstep(0.02f, 0.14f, min(min(nuv.x, 1.0f - nuv.x), min(nuv.y, 1.0f - nuv.y)));
    float4 t0 = float4(0.0f), t1 = float4(0.0f);
    if (w_n > 0.999f) {
        t0 = near_tex0.Sample(aniso_samp, saturate(nuv)); t1 = near_tex1.Sample(aniso_samp, saturate(nuv));
    } else {
        if (w_c < 0.999f) { t0 = far_tex0.Sample(aniso_samp, fuv); t1 = far_tex1.Sample(aniso_samp, fuv); }
        if (w_c > 0.001f) {
            float4 ct0 = clip_tex0.Sample(aniso_samp, saturate(cuv)), ct1 = clip_tex1.Sample(aniso_samp, saturate(cuv));
            t0 = (w_c > 0.999f) ? ct0 : lerp(t0, ct0, w_c); t1 = (w_c > 0.999f) ? ct1 : lerp(t1, ct1, w_c);
        }
        if (w_n > 0.001f) {
            t0 = lerp(t0, near_tex0.Sample(aniso_samp, saturate(nuv)), w_n);
            t1 = lerp(t1, near_tex1.Sample(aniso_samp, saturate(nuv)), w_n);
        }
    }

    float dist = length(u.camera_pos_exp.xyz - inp.world_pos);
    float3 alb_f = float3(lod_srgb_to_linear_h(half3(t0.rgb)));
    float wave_lum = 1.0f;
    float2 wdir = normalize(u.wind_fog_cfg.xy + float2(1e-4f, 0.0f));
    alb_f = biome_eval_far_grass_match(alb_f, saturate(t1.a), dist, inp.world_pos.xz, wdir, u.wind_fog_cfg.z, u.camera_fwd_time.w, u.grid_cfg.w, wave_lum);
    // Keep distant trail & hills crisp beyond clipmap (0 blurry/melted transition at 20-60m!)
    float far_det_w = smoothstep(22.0f, 44.0f, dist);
    if (far_det_w > 0.01f) {
        float2 p2 = inp.world_pos.xz * 2.2f, i2 = floor(p2), f2 = frac(p2);
        f2 = f2 * f2 * (3.0f - 2.0f * f2);
        float a = frac(sin(dot(i2, float2(127.1f, 311.7f))) * 43758.5453f);
        float b = frac(sin(dot(i2 + float2(1.0f, 0.0f), float2(127.1f, 311.7f))) * 43758.5453f);
        float c = frac(sin(dot(i2 + float2(0.0f, 1.0f), float2(127.1f, 311.7f))) * 43758.5453f);
        float d = frac(sin(dot(i2 + float2(1.0f, 1.0f), float2(127.1f, 311.7f))) * 43758.5453f);
        alb_f *= lerp(1.0f, 0.80f + 0.40f * lerp(lerp(a, b, f2.x), lerp(c, d, f2.x), f2.y), far_det_w);
    }
    half3 alb = half3(alb_f);
    // Prevent bare shiny soil glare on mid/far fertile grass slopes
    float rgh_f = max(t0.a, 0.04f);
    rgh_f = lerp(rgh_f, max(rgh_f, 0.90f), smoothstep(10.0f, 30.0f, dist) * smoothstep(0.20f, 0.60f, saturate(t1.a)));
    half rgh = half(rgh_f);
    float nx = clamp(t1.g, -0.95f, 0.95f), nz = clamp(t1.b, -0.95f, 0.95f);
    half3 N = normalize(half3(float3(nx, sqrt(max(1.0f - nx * nx - nz * nz, 0.04f)), nz)));

    float3 V_f = normalize(u.camera_pos_exp.xyz - inp.world_pos), L_f = normalize(u.light_dir_sun.xyz);
    half3 V = half3(V_f), L = half3(L_f), H = normalize(V + L);

    float3 dN = fwidth(float3(N));
    rgh = clamp(half(sqrt(saturate(float(rgh * rgh) + min(0.55f * dot(dN, dN), 0.42f)))), 0.04h, 0.97h);

    float shd_vis = gg_sample_shadow_pcf(shd_tex, shd_samp, inp.light_clip, 0.0009f);
    float occ = 0.0f;
    if (dist < 14.0f && w_c > 0.5f) {
        float h0 = t1.r; float2 l_step = L_f.xz * (0.038f * u.clip_origin_span.w);
        for (int s = 1; s <= 4; ++s) {
            float hs = clip_tex1.SampleLevel(aniso_samp, saturate(cuv) + l_step * float(s), 0.0f).r;
            occ = max(occ, saturate((hs - (h0 + float(s) * 0.038f * max(L_f.y, 0.15f))) * 26.0f));
        }
    }
    half vis = half(shd_vis * (1.0f - occ * 0.65f));

    half NdotL = saturate(dot(N, L)), NdotV = max(dot(N, V), 0.05h);
    half3 F0 = half3(0.035h); half dapple = half(eval_biome_sun_fast(inp.world_pos.xz, u.grid_cfg.w));
    half3 spec = lod_ggx_specular_h(saturate(dot(N, H)), NdotV, NdotL, saturate(dot(V, H)), rgh, F0) * (1.0h - smoothstep(0.76h, 0.94h, rgh) * 0.72h);
    half3 direct = (lod_eon_diffuse_h(alb, rgh, NdotL, NdotV, dot(L, V)) + spec) * half3(u.light_col_amb.rgb) * (half(u.light_dir_sun.w) * NdotL * dapple * vis);

    float moss_w = saturate((float(alb.g) - float(alb.r) * 1.12f) * 12.0f) * smoothstep(0.72f, 0.88f, float(rgh));
    half3 sheen = half3(moss_charlie_sheen_fuzz(float(NdotV), 0.86f, float3(0.14f, 0.20f, 0.06f)) * moss_w * float(dapple * vis));

    half3 env_d = lerp(half3(0.10h, 0.12h, 0.16h), half3(0.22h, 0.38h, 0.62h), saturate(N.y * 0.5h + 0.5h));
    half3 env_s = lod_sky_eval_h(reflect(-V, N), L) * (1.0h - rgh * 0.78h);
    half omv = saturate(1.0h - NdotV); half omv2 = omv * omv;
    half3 F_ibl = F0 + (max(half3(1.0h - rgh), F0) - F0) * (omv2 * omv2 * omv);
    half3 rad = direct + sheen + ((1.0h - F_ibl) * alb * env_d + F_ibl * env_s) * half(u.light_col_amb.w);

    half fog_t = half(1.0f - exp(-max(dist - 12.0f, 0.0f) * u.wind_fog_cfg.w));
    half3 fog_col = lerp(half3(0.16h, 0.20h, 0.26h), half3(0.92h, 0.60h, 0.28h), pow(saturate(dot(-V, L)), 2.6h));
    return float4(float3(lod_agx_h(lerp(rad, fog_col * half(u.light_dir_sun.w * 0.13f), fog_t) * half(u.camera_pos_exp.w))), 1.0f);
}

public struct SkyVSOut { public float4 clip_pos : SV_Position; public float2 ndc : TEXCOORD0; };
[shader("vertex")]
public SkyVSOut vs_sky(uint vid : SV_VertexID) {
    float2 pos = float2((vid == 1u) ? 3.0f : -1.0f, (vid == 2u) ? 3.0f : -1.0f);
    SkyVSOut o = { float4(pos, 1.0f, 1.0f), pos }; return o;
}
[shader("fragment")]
public float4 fs_sky(SkyVSOut inp, ConstantBuffer<GrassFrameUniforms> u) : SV_Target0 {
    float3 d = normalize(u.camera_fwd_time.xyz + u.sky_right_aspect.xyz * (inp.ndc.x * u.sky_right_aspect.w * u.sky_up_tanfov.w) + u.sky_up_tanfov.xyz * (inp.ndc.y * u.sky_up_tanfov.w));
    half3 L = half3(normalize(u.light_dir_sun.xyz)), sky = lod_sky_eval_h(half3(d), L) * 0.85h;
    half haz = exp(-abs(half(d.y)) * 7.5h);
    half3 warm_haze = lerp(half3(0.24h, 0.26h, 0.34h), half3(1.15h, 0.76h, 0.36h), pow(saturate(dot(half3(d), L)), 4.0h));
    float3 col = float3(lod_agx_h(lerp(sky, warm_haze, haz * 0.78h) * half(u.camera_pos_exp.w))) + (gi_blue_noise(inp.clip_pos.xy) - 0.5f) * (1.2f / 255.0f);
    return float4(saturate(col), 1.0f);
}
