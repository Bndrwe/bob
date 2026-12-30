// Bob Procedural Biome Generation — Onda 3B: 100% GPU Physics & Interaction
// Elastic foliage bending (active footsteps/body/gusts + 2-4s persistent footstep trail),
// Blue-Noise screen-space dither helper, and GPU Loose Dry Leaves (4,096 V-folded 3D leaves).
// Targets: Metal MSL (macOS), Vulkan SPIR-V, D3D12 HLSL SM 6.0 (Windows). MIT/Apache-2.0.

module ground_interaction;

import biome_field;
import surface_lod;

public static const uint  GI_MAX_IMPULSES = 16u;
public static const float GI_PI           = 3.14159265358979323846f;
public static const float GI_TAU          = 6.28318530717958647692f;

public struct InteractionImpulse {
    public float4 pos_radius;   // xyz = world_pos, w = radius (m)
    public float4 vel_kind;     // xyz = velocity (m/s), w = kind (0=step/body, 1=gust, 2=strike)
    public float4 strength_age; // x = strength, y = age_s (0=live, >0=trail), z = active, w = pad
};

public struct LooseLeafState {
    public float4 pos_state;    // xyz = world_pos, w = state (0=sleeping, 1=active)
    public float4 vel_yaw;      // xyz = velocity,  w = yaw
    public float4 rot_size;     // x = pitch, y = roll, z = size_m, w = color_seed
    public float4 ang_vel_age;  // xyz = angular_vel, w = active_time
};

public struct LeafIndirectArgs {
    public uint vertexCount, instanceCount, vertexStart, baseInstance;
};

public struct LeafFrameUniforms {
    public float4x4 view_proj, light_view_proj;
    public float4   camera_pos_exp, camera_fwd_time, light_dir_sun, light_col_amb;
    public float4   clip_origin_span, far_origin_span, wind_fog_cfg;
    public float4   player_pos_dt;   // xyz = player/focus pos, w = dt_s
    public uint4    leaf_cfg;        // x = leaf_count, y = impulse_count, z = seed, w = reset_flag
    public float4   frustum_planes[4];
};

static uint gi_pcg(uint v) {
    uint s = v * 747796405u + 2891336453u;
    uint w = ((s >> ((s >> 28u) + 4u)) ^ s) * 277803737u;
    return (w >> 22u) ^ w;
}

static float gi_hash11(uint v) {
    return float(gi_pcg(v) & 0x00FFFFFFu) * (1.0f / 16777216.0f);
}

// High-frequency Interleaved Gradient / Blue-Noise screen-space dither [0..1)
public float gi_blue_noise(float2 pixel_xy) {
    float3 magic = float3(0.06711056f, 0.00583715f, 52.9829189f);
    return frac(magic.z * frac(dot(floor(pixel_xy), magic.xy)));
}

// Evaluates cumulative elastic foliage bend vector (world XZ push + Y depression) from active
// footsteps, body, gusts, and 2-4s decaying persistent footstep trail.
public float3 gi_eval_foliage_bend(
    float3 world_pos, float stiffness,
    StructuredBuffer<InteractionImpulse> impulses, uint impulse_count
) {
    float3 bend = float3(0.0f);
    uint n = min(impulse_count, GI_MAX_IMPULSES);
    for (uint i = 0u; i < n; ++i) {
        InteractionImpulse imp = impulses[i];
        if (imp.strength_age.z < 0.5f) continue;
        float radius = max(imp.pos_radius.w, 0.10f);
        float2 d_xz = world_pos.xz - imp.pos_radius.xz;
        float dist2 = dot(d_xz, d_xz);
        if (dist2 >= radius * radius) continue;

        float dist = sqrt(max(dist2, 1e-6f));
        float falloff = 1.0f - dist / radius;
        falloff = falloff * falloff * (3.0f - 2.0f * falloff);

        float age = max(imp.strength_age.y, 0.0f);
        float decay = (age > 0.001f) ? (exp(-age * 0.62f) * smoothstep(4.0f, 1.8f, age)) : 1.0f;
        float kind = imp.vel_kind.w;
        float str = imp.strength_age.x * falloff * decay / max(stiffness, 0.25f);

        float2 out_dir = (dist > 0.02f) ? (d_xz / dist) : normalize(imp.vel_kind.xz + float2(0.01f, 0.0f));
        float2 dir_xz = (kind > 0.5f && kind < 1.5f)
            ? normalize(imp.vel_kind.xz + out_dir * 0.25f + float2(1e-4f, 0.0f))
            : normalize(out_dir + imp.vel_kind.xz * 0.22f);

        bend.xz += dir_xz * (str * 0.58f);
        bend.y  -= str * ((kind > 0.5f && kind < 1.5f) ? 0.18f : 0.42f);
    }
    float len_xz = length(bend.xz);
    if (len_xz > 0.92f) bend.xz *= (0.92f / len_xz);
    bend.y = max(bend.y, -0.78f);
    return bend;
}

static float gi_sample_ground_h(
    float2 wxz, float4 clip_os, float4 far_os,
    Texture2D<float4> clip_tex1, Texture2D<float4> far_tex1, SamplerState lin_samp
) {
    float2 cuv = (wxz - clip_os.xy) * clip_os.w;
    if (cuv.x > 0.02f && cuv.x < 0.98f && cuv.y > 0.02f && cuv.y < 0.98f)
        return clip_tex1.SampleLevel(lin_samp, cuv, 0.0f).r;
    float2 fuv = saturate((wxz - far_os.xy) * far_os.w);
    return far_tex1.SampleLevel(lin_samp, fuv, 0.0f).r;
}

static float gi_sample_shadow_pcf(Texture2D<float> smap, SamplerState ssamp, float4 lclip, float bias) {
    float3 p = lclip.xyz / max(lclip.w, 1e-5f);
    float2 uv = float2(p.x * 0.5f + 0.5f, 0.5f - p.y * 0.5f);
    if (uv.x < 0.01f || uv.x > 0.99f || uv.y < 0.01f || uv.y > 0.99f || p.z <= 0.0f || p.z >= 1.0f) return 1.0f;
    float vis = 0.0f;
    for (int y = -1; y <= 1; ++y)
        for (int x = -1; x <= 1; ++x)
            vis += (p.z - bias <= smap.SampleLevel(ssamp, uv + float2(float(x), float(y)) * (1.0f / 2048.0f), 0.0f)) ? 1.0f : 0.0f;
    return vis * (1.0f / 9.0f);
}

// Compute 1: clear loose leaf indirect draw args (18 verts = 6 tris V-folded curled dry leaf)
[shader("compute")] [numthreads(1, 1, 1)]
public void cs_clear_leaf_indirect(uint3 tid : SV_DispatchThreadID, RWStructuredBuffer<LeafIndirectArgs> io_args) {
    if (tid.x > 0u) return;
    LeafIndirectArgs a = { 18u, 0u, 0u, 0u };
    io_args[0] = a;
}

// Compute 2: initialize 4,096 dry fallen leaves within 20m radius of player, resting on heightmap
[shader("compute")] [numthreads(64, 1, 1)]
public void cs_init_loose_leaves(
    uint3 tid : SV_DispatchThreadID,
    ConstantBuffer<LeafFrameUniforms> u,
    Texture2D<float4> clip_tex1, Texture2D<float4> far_tex1, SamplerState lin_samp,
    RWStructuredBuffer<LooseLeafState> io_leaves
) {
    uint idx = tid.x;
    if (idx >= u.leaf_cfg.x) return;
    uint s = u.leaf_cfg.z ^ (idx * 0x9E3779B9u + 0x517CC1B7u);
    float r_u = gi_hash11(s + 1u);
    float ang = gi_hash11(s + 2u) * GI_TAU;
    // Concentrate ~55% of leaves within 0.2..6.5m of trail/player and rest out to 20m
    float rad = (r_u < 0.55f) ? (sqrt(r_u / 0.55f) * 6.5f) : (6.5f + sqrt((r_u - 0.55f) / 0.45f) * 13.5f);
    float2 wxz = u.player_pos_dt.xz + float2(cos(ang), sin(ang)) * rad;
    float gh = gi_sample_ground_h(wxz, u.clip_origin_span, u.far_origin_span, clip_tex1, far_tex1, lin_samp);

    float yaw   = gi_hash11(s + 3u) * GI_TAU;
    float pitch = (gi_hash11(s + 4u) - 0.5f) * 0.24f;
    float roll  = (gi_hash11(s + 5u) - 0.5f) * 0.24f;
    float size  = lerp(0.024f, 0.048f, gi_hash11(s + 6u));
    float cseed = gi_hash11(s + 7u);

    LooseLeafState st;
    st.pos_state   = float4(wxz.x, gh + 0.005f, wxz.y, 0.0f); // sleeping on ground
    st.vel_yaw     = float4(0.0f, 0.0f, 0.0f, yaw);
    st.rot_size    = float4(pitch, roll, size, cseed);
    st.ang_vel_age = float4(0.0f, 0.0f, 0.0f, 0.0f);
    io_leaves[idx] = st;
}

// Compute 3: update loose leaf physics (sleeping -> wake on impulse/gust -> aerodynamic flutter -> land) + frustum cull
[shader("compute")] [numthreads(64, 1, 1)]
public void cs_update_loose_leaves(
    uint3 tid : SV_DispatchThreadID,
    ConstantBuffer<LeafFrameUniforms> u,
    StructuredBuffer<InteractionImpulse> impulses,
    Texture2D<float4> clip_tex1, Texture2D<float4> far_tex1, SamplerState lin_samp,
    RWStructuredBuffer<LooseLeafState> io_leaves,
    RWStructuredBuffer<uint> out_visible,
    RWStructuredBuffer<LeafIndirectArgs> io_args
) {
    uint idx = tid.x;
    if (idx >= u.leaf_cfg.x) return;
    LooseLeafState st = io_leaves[idx];
    float3 pos = st.pos_state.xyz;
    float state = st.pos_state.w;
    float3 vel = st.vel_yaw.xyz;
    float yaw = st.vel_yaw.w, pitch = st.rot_size.x, roll = st.rot_size.y;
    float3 avel = st.ang_vel_age.xyz;
    float act_t = st.ang_vel_age.w;
    float dt = clamp(u.player_pos_dt.w, 0.001f, 0.05f);
    uint n_imp = min(u.leaf_cfg.y, GI_MAX_IMPULSES);

    // Wake sleeping leaves when an active impulse or wind gust passes within < 2.0m
    for (uint i = 0u; i < n_imp; ++i) {
        InteractionImpulse imp = impulses[i];
        if (imp.strength_age.z < 0.5f || imp.strength_age.y > 0.35f) continue;
        float wake_r = max(imp.pos_radius.w, 2.0f);
        float3 d = pos - imp.pos_radius.xyz;
        float d2 = dot(d.xz, d.xz);
        if (d2 < wake_r * wake_r) {
            float dist = sqrt(max(d2, 1e-5f));
            float fall = saturate(1.0f - dist / wake_r);
            float h1 = gi_hash11(idx * 37u + i * 17u + u.leaf_cfg.z);
            float h2 = gi_hash11(idx * 73u + i * 29u + u.leaf_cfg.z);
            float2 out_xz = (dist > 0.03f) ? (d.xz / dist) : float2(cos(h1 * GI_TAU), sin(h1 * GI_TAU));
            float kick = imp.strength_age.x * fall;
            if (state < 0.5f && kick > 0.16f) {
                state = 1.0f;
                act_t = 0.0f;
                vel += float3(out_xz.x * (0.65f + h1 * 0.85f), 0.78f + h2 * 1.05f, out_xz.y * (0.65f + h1 * 0.85f)) * kick;
                vel += imp.vel_kind.xyz * (0.35f * fall);
                avel = float3((h1 - 0.5f) * 9.0f, (h2 - 0.5f) * 11.0f, (h1 - h2) * 8.0f);
            } else if (state > 0.5f) {
                vel += (float3(out_xz.x, 0.42f, out_xz.y) * kick + imp.vel_kind.xyz * (0.28f * fall)) * dt * 2.4f;
            }
        }
    }

    if (state > 0.5f) {
        act_t += dt;
        float time = u.camera_fwd_time.w;
        float2 wdir = normalize(u.wind_fog_cfg.xy + float2(1e-4f, 0.0f));
        float seed_ph = st.rot_size.w * GI_TAU;
        // Aerodynamic flutter + wind advection + gentle dry-leaf gravity
        float flutter = sin(time * 8.5f + seed_ph + act_t * 6.0f);
        float3 aero = float3(
            wdir.x * u.wind_fog_cfg.z * 3.8f + cos(seed_ph + act_t * 5.2f) * 0.65f,
            -3.4f + abs(flutter) * 0.95f,
            wdir.y * u.wind_fog_cfg.z * 3.8f + sin(seed_ph + act_t * 4.7f) * 0.65f
        );
        vel += aero * dt;
        vel *= exp(-2.15f * dt); // air drag
        pos += vel * dt;

        yaw   += avel.y * dt;
        pitch += (avel.x + flutter * 2.5f) * dt;
        roll  += avel.z * dt;
        avel  *= exp(-1.1f * dt);

        float gh = gi_sample_ground_h(pos.xz, u.clip_origin_span, u.far_origin_span, clip_tex1, far_tex1, lin_samp);
        if (pos.y <= gh + 0.005f && vel.y <= 0.0f) {
            pos.y = gh + 0.005f;
            vel   = float3(0.0f);
            avel  = float3(0.0f);
            pitch *= 0.14f;
            roll  *= 0.14f;
            state = 0.0f; // back to sleeping
        }
    }

    st.pos_state   = float4(pos, state);
    st.vel_yaw     = float4(vel, yaw);
    st.rot_size    = float4(pitch, roll, st.rot_size.z, st.rot_size.w);
    st.ang_vel_age = float4(avel, act_t);
    io_leaves[idx] = st;

    // Frustum + distance cull for single DrawInstancedIndirect
    float dist = length(pos - u.camera_pos_exp.xyz);
    if (dist < 0.25f || dist > 28.0f) return;
    for (int p = 0; p < 4; ++p)
        if (dot(u.frustum_planes[p].xyz, pos) + u.frustum_planes[p].w < -0.25f) return;
    uint slot = 0u;
    InterlockedAdd(io_args[0].instanceCount, 1u, slot);
    if (slot < u.leaf_cfg.x) out_visible[slot] = idx;
}

// Procedural 6-triangle V-folded curled dry leaf (18 vertices, 0 alpha-cards!)
static void gi_eval_leaf_vertex(
    uint vid, LooseLeafState st,
    out float3 out_wp, out float3 out_n, out float2 out_uv
) {
    // 6-vertex ovate leaf mesh: 0=stem, 1=mid-left, 2=mid-center, 3=mid-right, 4=tip, 5=upper-left, 6=upper-right
    static const float3 kPts[7] = {
        float3( 0.00f,  0.002f, -0.52f), // 0: base stem
        float3(-0.36f,  0.065f, -0.06f), // 1: mid left (curled up in V)
        float3( 0.00f, -0.015f, -0.02f), // 2: midrib center
        float3( 0.36f,  0.065f, -0.06f), // 3: mid right (curled up in V)
        float3(-0.26f,  0.080f,  0.28f), // 4: upper left
        float3( 0.26f,  0.080f,  0.28f), // 5: upper right
        float3( 0.00f,  0.040f,  0.56f)  // 6: curled tip
    };
    static const float2 kUVs[7] = {
        float2(0.0f, 0.0f), float2(-1.0f, 0.42f), float2(0.0f, 0.45f), float2(1.0f, 0.42f),
        float2(-0.8f, 0.78f), float2(0.8f, 0.78f), float2(0.0f, 1.0f)
    };
    static const uint kIdx[18] = {
        0u, 1u, 2u,  0u, 2u, 3u,
        1u, 4u, 2u,  2u, 5u, 3u,
        4u, 6u, 2u,  2u, 6u, 5u
    };
    uint vi = kIdx[min(vid, 17u)];
    float3 lp = kPts[vi] * st.rot_size.z;
    out_uv = kUVs[vi];

    // Local V-fold normal
    float3 ln = normalize(float3(-sign(out_uv.x) * 0.26f, 1.0f, -0.10f));

    // Euler rotation: roll (Z) -> pitch (X) -> yaw (Y)
    float cy = cos(st.vel_yaw.w),  sy = sin(st.vel_yaw.w);
    float cp = cos(st.rot_size.x), sp = sin(st.rot_size.x);
    float cr = cos(st.rot_size.y), sr = sin(st.rot_size.y);

    float3 r1 = float3(lp.x * cr - lp.y * sr, lp.x * sr + lp.y * cr, lp.z);
    float3 r2 = float3(r1.x, r1.y * cp - r1.z * sp, r1.y * sp + r1.z * cp);
    float3 r3 = float3(r2.x * cy + r2.z * sy, r2.y, -r2.x * sy + r2.z * cy);

    float3 n1 = float3(ln.x * cr - ln.y * sr, ln.x * sr + ln.y * cr, ln.z);
    float3 n2 = float3(n1.x, n1.y * cp - n1.z * sp, n1.y * sp + n1.z * cp);
    out_n  = normalize(float3(n2.x * cy + n2.z * sy, n2.y, -n2.x * sy + n2.z * cy));
    out_wp = st.pos_state.xyz + r3;
}

public struct LeafVSOut {
    public float4 clip_pos   : SV_Position;
    public float3 world_pos  : TEXCOORD0;
    public float3 normal_w   : TEXCOORD1;
    public float4 light_clip : TEXCOORD2;
    public float4 uv_seed_st : TEXCOORD3; // xy=uv, z=color_seed, w=airborne_state
};

[shader("vertex")]
public float4 vs_loose_leaf_shadow(
    uint vid : SV_VertexID, uint iid : SV_InstanceID,
    ConstantBuffer<LeafFrameUniforms> u,
    StructuredBuffer<LooseLeafState> leaves,
    StructuredBuffer<uint> visible_indices
) : SV_Position {
    float3 wp, wn; float2 uv;
    gi_eval_leaf_vertex(vid, leaves[visible_indices[iid]], wp, wn, uv);
    return mul(u.light_view_proj, float4(wp, 1.0f));
}

[shader("vertex")]
public LeafVSOut vs_loose_leaf(
    uint vid : SV_VertexID, uint iid : SV_InstanceID,
    ConstantBuffer<LeafFrameUniforms> u,
    StructuredBuffer<LooseLeafState> leaves,
    StructuredBuffer<uint> visible_indices
) {
    LooseLeafState st = leaves[visible_indices[iid]];
    float3 wp, wn; float2 uv;
    gi_eval_leaf_vertex(vid, st, wp, wn, uv);
    LeafVSOut o = {
        mul(u.view_proj, float4(wp, 1.0f)), wp, wn,
        mul(u.light_view_proj, float4(wp, 1.0f)),
        float4(uv, st.rot_size.w, st.pos_state.w)
    };
    return o;
}

[shader("fragment")]
public float4 fs_loose_leaf(
    LeafVSOut inp,
    ConstantBuffer<LeafFrameUniforms> u,
    Texture2D<float> shd_tex, SamplerState shd_samp
) : SV_Target0 {
    float3 N = normalize(inp.normal_w);
    float3 V = normalize(u.camera_pos_exp.xyz - inp.world_pos);
    float3 L = normalize(u.light_dir_sun.xyz);
    if (dot(N, V) < 0.0f) N = -N;
    float3 H = normalize(V + L);

    float cseed = inp.uv_seed_st.z;
    float airborne = inp.uv_seed_st.w;
    float2 luv = inp.uv_seed_st.xy;
    float midrib = 1.0f - smoothstep(0.0f, 0.16f, abs(luv.x));
    float lateral_v = 0.5f + 0.5f * sin((luv.y * 16.0f - abs(luv.x) * 7.5f) * 2.0f);
    float mottle = bf_fbm2(inp.world_pos.xz * 34.0f + luv * 4.0f, u.leaf_cfg.z ^ 0x1EAFu);
    float edge_d = smoothstep(0.65f, 1.0f, abs(luv.x)) * 0.30f;
    // Natural damp forest-floor autumn leaf palette (dark umber, chestnut, burnt ochre, muted amber)
    float3 c_umber  = float3(0.048f, 0.024f, 0.011f);
    float3 c_chest  = float3(0.115f, 0.052f, 0.017f);
    float3 c_ochre  = float3(0.185f, 0.095f, 0.025f);
    float3 albedo   = (cseed < 0.5f) ? lerp(c_umber, c_chest, cseed * 2.0f) : lerp(c_chest, c_ochre, (cseed - 0.5f) * 2.0f);
    albedo *= lerp(1.0f, 0.68f, midrib) * lerp(0.84f, 1.10f, lateral_v * 0.5f + mottle * 0.5f) * (1.0f - edge_d);
    albedo = lerp(albedo, float3(0.028f, 0.018f, 0.010f), smoothstep(0.64f, 0.86f, mottle) * 0.45f);

    float rough = clamp(lerp(0.82f, 0.62f, cseed) + (mottle - 0.5f) * 0.16f, 0.55f, 0.90f);
    float shd = lerp(0.32f, 1.0f, gi_sample_shadow_pcf(shd_tex, shd_samp, inp.light_clip, 0.0012f));
    float dapple = eval_biome_sun_fast(inp.world_pos.xz, u.leaf_cfg.z);
    float NdotL = saturate(dot(N, L) * 0.80f + 0.20f);
    float NdotV = max(dot(N, V), 0.06f);
    float3 spec = float3(lod_ggx_specular_h(half(saturate(dot(N, H))), half(NdotV), half(NdotL), half(saturate(dot(V, H))), half(rough), half3(0.030h)));
    float sss = pow(saturate(dot(V, -(L + N * 0.25f))), 3.2f) * lerp(0.15f, 0.72f, airborne);
    float3 sss_col = float3(0.24f, 0.12f, 0.025f) * sss;

    float3 direct = (albedo * (NdotL / GI_PI) + spec * saturate(dot(N, L)) * 0.45f + sss_col)
                  * (u.light_col_amb.rgb * (u.light_dir_sun.w * dapple * shd));
    float3 env_d = lerp(float3(0.10f, 0.12f, 0.15f), float3(0.22f, 0.36f, 0.58f), saturate(N.y * 0.5f + 0.5f));
    half3 rad = half3(direct + albedo * env_d * u.light_col_amb.w);

    float dist = length(u.camera_pos_exp.xyz - inp.world_pos);
    half fog_t = half(1.0f - exp(-max(dist - 12.0f, 0.0f) * u.wind_fog_cfg.w));
    half3 fog_col = lerp(half3(0.16h, 0.20h, 0.26h), half3(0.92h, 0.60h, 0.28h), pow(saturate(dot(half3(-V), half3(L))), 2.6h));
    return float4(float3(lod_agx_h(lerp(rad, fog_col * half(u.light_dir_sun.w * 0.13f), fog_t) * half(u.camera_pos_exp.w))), 1.0f);
}
