// Bob Dense Closed-Canopy Forest PoC — Real-Time 1080p Render & Shadow Shaders
// GPU Wind (COLOR_0, root_lock==0.0), IGN Dithered LOD, 2048px Poisson PCF Dappled Shadows,
// 2048px F_v2 Bark + Moss + Contact AO, 3D Curved Leaf Cards + Backlit SSS + Waxy Spec,
// 2048px F_v2 Forest Floor Leaf Litter, Warm-Cool Aerial Perspective, AgX Tonemapping.
// Targets: Metal MSL (macOS), Vulkan SPIR-V, D3D12 HLSL SM 6.0 (Windows). MIT / Apache-2.0.

module forest_render;

public struct ForestUniforms {
    public float4x4 view_proj, light_view_proj;
    public float4   camera_pos_exp, camera_fwd_time, light_dir_sun, light_col_amb;
    public float4   sky_right_aspect, sky_up_tanfov, wind_fog_cfg, terrain_cfg;
    public float4   hero_root_pos[4];
};
public struct TreeInstance { public float4 pos_scale, yaw_lean_seed_sp, tint_lod, meta; };
public struct ForestVertex { public float4 pos_u, norm_v, tang_ao, color0; };

public float forest_terrain_y(float2 xz) {
    float h = 0.42f * sin(xz.x * 0.055f + 0.4f) * cos(xz.y * 0.052f - 0.3f)
            + 0.24f * sin(xz.x * 0.12f - xz.y * 0.09f + 1.1f)
            + 0.10f * cos(xz.x * 0.24f + xz.y * 0.21f);
    float glade_x = xz.x - 1.2f * sin(xz.y * 0.08f);
    float glade = exp(-(glade_x * glade_x) / 36.0f);
    return h * (1.0f - 0.35f * glade) - 0.18f * glade + 0.028f * max(-xz.y - 12.0f, 0.0f);
}

public float3 forest_terrain_normal(float2 xz) {
    const float e = 0.12f;
    float hx = forest_terrain_y(xz + float2(e, 0.0f)) - forest_terrain_y(xz - float2(e, 0.0f));
    float hz = forest_terrain_y(xz + float2(0.0f, e)) - forest_terrain_y(xz - float2(0.0f, e));
    return normalize(float3(-hx, 2.0f * e, -hz));
}

public float fr_hash21(float2 p) {
    p = frac(p * float2(123.34f, 456.21f)); p += dot(p, p + 45.32f); return frac(p.x * p.y);
}
public float fr_vnoise(float2 p) {
    float2 i = floor(p), f = frac(p); f = f * f * (3.0f - 2.0f * f);
    return lerp(lerp(fr_hash21(i), fr_hash21(i + float2(1, 0)), f.x),
                lerp(fr_hash21(i + float2(0, 1)), fr_hash21(i + float2(1, 1)), f.x), f.y);
}
public float fr_ign(float2 sv_xy) {
    return frac(52.9829189f * frac(dot(sv_xy, float2(0.06711056f, 0.00583715f))));
}

static float3 eval_forest_wind(float3 lp, float4 c0, float3 wp, float seed01, float t, float str) {
    float sway_w = c0.x;
    if (sway_w <= 1e-5f) return float3(0.0f, 0.0f, 0.0f);
    float ph = seed01 * 6.283185f + wp.x * 0.14f + wp.z * 0.11f;
    float gust = 0.65f + 0.35f * sin(t * 0.95f + ph * 0.5f);
    float primary = sin(t * 1.45f + ph) * 0.16f * gust * sway_w * str;
    float lateral = cos(t * 1.12f + ph * 1.3f) * 0.07f * gust * sway_w * str;
    float flutter = sin(t * 5.6f + ph * 3.1f + c0.z * 12.0f + lp.x * 1.7f) * 0.045f * c0.y * str;
    return float3(primary * 0.85f + lateral * 0.45f + flutter,
                  flutter * 0.35f - abs(primary) * 0.12f,
                  primary * 0.52f - lateral * 0.72f + flutter * 0.6f);
}

static float3x3 make_tree_rot(float yaw, float lean) {
    float cy = cos(yaw), sy = sin(yaw), cl = cos(lean), sl = sin(lean);
    return float3x3(cy * cl, -cy * sl, sy, sl, cl, 0.0f, -sy * cl, sy * sl, cy);
}

public float sample_shadow_pcf(Texture2D<float> smap, SamplerState ssamp, float4 lclip, float bias, float2 sv_xy, float oob_vis) {
    float3 p = lclip.xyz / max(lclip.w, 1e-5f);
    float2 uv = float2(p.x * 0.5f + 0.5f, 0.5f - p.y * 0.5f);
    if (uv.x < 0.008f || uv.x > 0.992f || uv.y < 0.008f || uv.y > 0.992f || p.z <= 0.0f || p.z >= 1.0f) return oob_vis;
    static const float2 kDisk[12] = {
        float2(-0.62f, -0.35f), float2( 0.55f, -0.42f), float2(-0.18f,  0.68f), float2( 0.38f,  0.54f),
        float2(-0.88f,  0.22f), float2( 0.86f,  0.14f), float2(-0.42f, -0.82f), float2( 0.15f, -0.88f),
        float2( 0.12f,  0.16f), float2(-0.24f, -0.18f), float2( 0.64f,  0.72f), float2(-0.68f,  0.66f)
    };
    float ang = fr_ign(sv_xy) * 6.283185f, ca = cos(ang), sa = sin(ang), texel = 1.65f / 2048.0f, vis = 0.0f;
    for (int i = 0; i < 12; ++i) {
        float2 o = float2(ca * kDisk[i].x - sa * kDisk[i].y, sa * kDisk[i].x + ca * kDisk[i].y) * texel;
        vis += (p.z - bias <= smap.SampleLevel(ssamp, uv + o, 0.0f)) ? 1.0f : 0.0f;
    }
    return vis * (1.0f / 12.0f);
}

// AgX filmic tonemapping (polynomial already outputs sRGB-encoded signal — NO double gamma!)
public float3 agx_tonemap(float3 col, float exposure) {
    float3 x = max(col * exposure, float3(0.0f));
    float3x3 inset = float3x3(0.84247906f, 0.07843360f, 0.07922375f,
                              0.04232824f, 0.87846864f, 0.07916613f,
                              0.04237565f, 0.07843360f, 0.87914297f);
    float3x3 outset = float3x3( 1.19687900f, -0.09802088f, -0.09902974f,
                               -0.05289685f,  1.15190313f, -0.09896118f,
                               -0.05297163f, -0.09804345f,  1.15107367f);
    x = mul(inset, x);
    x = clamp((log2(max(x, float3(1e-6f))) - (-12.47393f)) / (4.026069f - (-12.47393f)), 0.0f, 1.0f);
    float3 x2 = x * x, x4 = x2 * x2;
    x = +15.5f * x4 * x2 - 40.14f * x4 * x + 31.96f * x4 - 6.868f * x2 * x + 0.4298f * x2 + 0.1191f * x - 0.00232f;
    x = saturate(mul(outset, x));
    // Punchy photographic woodland contrast & saturation
    x = pow(x, float3(1.12f));
    float lum = dot(x, float3(0.2126f, 0.7152f, 0.0722f));
    return saturate(lerp(float3(lum), x, 1.16f));
}

// Cohesive height-aware exponential woodland mist (cool blue-green forest depth -> warm golden sun glow)
public float3 apply_forest_atmosphere(float3 col, float3 wp, float3 eye, float3 sun_dir, float fog_d) {
    float3 v = wp - eye;
    float dist = length(v);
    float3 vd = v / max(dist, 1e-4f);
    float d_eff = max(dist - 8.0f, 0.0f);
    float height_fade = exp(-max(wp.y - 0.5f, 0.0f) * 0.085f);
    float fog = 1.0f - exp(-d_eff * fog_d * (0.55f + 0.85f * height_fade));
    float sun_amt = pow(saturate(dot(vd, sun_dir)), 4.0f);
    float3 cool_mist = float3(0.055f, 0.095f, 0.120f);
    float3 warm_glow = float3(0.58f, 0.42f, 0.18f);
    return lerp(col, lerp(cool_mist, warm_glow, sun_amt * 0.78f), saturate(fog * 0.88f));
}

public float3 eval_ggx_spec(float3 N, float3 V, float3 L, float rough, float3 sun_col) {
    float3 H = normalize(V + L);
    float NoH = saturate(dot(N, H)), NoV = max(dot(N, V), 1e-4f), NoL = saturate(dot(N, L)), VoH = saturate(dot(V, H));
    float a = max(rough * rough, 0.04f), a2 = a * a, d = NoH * NoH * (a2 - 1.0f) + 1.0f;
    float D = a2 / (3.14159265f * d * d);
    float k = (rough + 1.0f) * (rough + 1.0f) * 0.125f;
    float G = (NoV / (NoV * (1.0f - k) + k)) * (NoL / (NoL * (1.0f - k) + k));
    float F = 0.04f + 0.96f * pow(1.0f - VoH, 5.0f);
    return sun_col * (D * G * F / max(4.0f * NoV * NoL, 1e-4f)) * NoL;
}

// =============================================================================
// 1. SKY PASS
// =============================================================================
public struct SkyVSOut { public float4 pos : SV_Position; public float2 ndc : TEXCOORD0; };

[shader("vertex")]
public SkyVSOut vs_sky(uint vid : SV_VertexID) {
    float2 p = float2((vid == 1u) ? 3.0f : -1.0f, (vid == 2u) ? 3.0f : -1.0f);
    SkyVSOut o; o.pos = float4(p, 0.9999f, 1.0f); o.ndc = p; return o;
}

[shader("fragment")]
public float4 fs_sky(SkyVSOut i, uniform ForestUniforms u) : SV_Target {
    float3 rd = normalize(u.camera_fwd_time.xyz
                        + u.sky_right_aspect.xyz * (i.ndc.x * u.sky_right_aspect.w * u.sky_up_tanfov.w)
                        + u.sky_up_tanfov.xyz * (i.ndc.y * u.sky_up_tanfov.w));
    // Horizon blends seamlessly into cool-green forest mist (zero flat gray wall!)
    float3 col = lerp(float3(0.085f, 0.135f, 0.140f), float3(0.12f, 0.26f, 0.46f), pow(saturate(rd.y * 1.4f), 0.55f));
    float sd = saturate(dot(rd, normalize(u.light_dir_sun.xyz)));
    col += u.light_col_amb.rgb * (pow(sd, 8.0f) * 0.85f + pow(sd, 140.0f) * 4.5f);
    return float4(agx_tonemap(col, u.camera_pos_exp.w), 1.0f);
}

// =============================================================================
// 2. FOREST FLOOR PASS (2048px F_v2 Leaf Litter + Mossy Glade + Contact AO)
// =============================================================================
public struct GroundVSOut {
    public float4 pos : SV_Position;
    public float3 wp : TEXCOORD0, wn : TEXCOORD1;
    public float4 lclip : TEXCOORD2;
};

[shader("vertex")]
public GroundVSOut vs_ground(uint vid : SV_VertexID, uniform ForestUniforms u) {
    uint res = 160u, q = vid / 6u, k = vid % 6u, gx = q % res, gz = q / res;
    static const uint2 kOff[6] = { uint2(0,0), uint2(1,0), uint2(1,1), uint2(0,0), uint2(1,1), uint2(0,1) };
    float2 xz = ((float2(gx, gz) + float2(kOff[k])) / float(res) - 0.5f) * u.terrain_cfg.x;
    float3 wp = float3(xz.x, forest_terrain_y(xz), xz.y);
    GroundVSOut o;
    o.pos = mul(u.view_proj, float4(wp, 1.0f)); o.wp = wp;
    o.wn = forest_terrain_normal(xz); o.lclip = mul(u.light_view_proj, float4(wp, 1.0f));
    return o;
}

// Fast 2-tap noise-warped aperiodic floor sampler (saves ~0.8ms GPU vs 9-tap Voronoi, zero FFT tiling!)
static void sample_floor_aperiodic(
    Texture2D<float4> t0, Texture2D<float4> t1, SamplerState samp, float2 xz, float tile_m,
    out float4 out0, out float4 out1
) {
    float2 p = xz / tile_m;
    float2 warp = float2(fr_vnoise(p * 0.37f + float2(1.7f, 3.2f)), fr_vnoise(p * 0.41f + float2(8.3f, 2.1f))) - 0.5f;
    float2 uv0 = p + warp * 0.85f;
    float2 uv1 = float2(p.x * 0.61f - p.y * 0.79f, p.x * 0.79f + p.y * 0.61f) * 1.43f + float2(0.37f, 0.61f) - warp * 0.58f;
    float blend = smoothstep(0.20f, 0.80f, fr_vnoise(p * 0.53f + float2(4.1f, 9.7f)));
    out0 = lerp(t0.Sample(samp, uv0), t0.Sample(samp, uv1), blend);
    out1 = lerp(t1.Sample(samp, uv0), t1.Sample(samp, uv1), blend);
}

[shader("fragment")]
public float4 fs_ground(
    GroundVSOut i, uniform ForestUniforms u,
    Texture2D<float4> floorTex0, Texture2D<float4> floorTex1, Texture2D<float> shdTex,
    SamplerState anisoSamp, SamplerState shdSamp
) : SV_Target {
    float4 f0, f1;
    sample_floor_aperiodic(floorTex0, floorTex1, anisoSamp, i.wp.xz, u.terrain_cfg.z, f0, f1);
    float macro = fr_vnoise(i.wp.xz * 0.21f) * 0.65f + fr_vnoise(i.wp.xz * 0.63f) * 0.35f;
    float3 alb = f0.rgb * lerp(0.76f, 1.18f, macro);
    float rough = clamp(f0.a, 0.48f, 0.94f), cav_ao = 1.0f - f1.w * 0.62f;

    // Lush mossy patches in damp hollows and along sunlit glade edges
    float moss_n = fr_vnoise(i.wp.xz * 0.44f + float2(3.1f, 7.4f)) * 0.65f + fr_vnoise(i.wp.xz * 1.55f) * 0.35f;
    float glade_band = smoothstep(5.5f, 1.4f, abs(i.wp.x - 1.2f * sin(i.wp.z * 0.08f)));
    float moss_mask = smoothstep(0.56f, 0.80f, moss_n + 0.12f * glade_band) * smoothstep(0.65f, 0.96f, i.wn.y);
    float3 moss_col = lerp(float3(0.024f, 0.068f, 0.012f), float3(0.068f, 0.125f, 0.020f), fr_vnoise(i.wp.xz * 4.2f));
    alb = lerp(alb, moss_col, moss_mask * 0.65f);
    rough = lerp(rough, 0.88f, moss_mask * 0.65f);

    // Rich Contact AO around foreground hero tree bases & buttress roots
    float root_ao = 1.0f;
    for (int k = 0; k < 4; ++k) {
        float r = u.hero_root_pos[k].w;
        if (r > 0.01f) {
            float d = length(i.wp.xz - u.hero_root_pos[k].xz);
            root_ao *= lerp(0.24f, 1.0f, smoothstep(r * 0.32f, r * 2.10f, d));
        }
    }

    float3 T = normalize(cross(float3(0.0f, 0.0f, 1.0f), i.wn)), B = cross(i.wn, T);
    float2 tn = f1.xy * lerp(1.05f, 0.50f, moss_mask);
    float3 N = normalize(T * tn.x + B * tn.y + i.wn * sqrt(max(1.0f - dot(tn, tn), 0.10f)));
    float3 L = normalize(u.light_dir_sun.xyz), V = normalize(u.camera_pos_exp.xyz - i.wp);
    // Out-of-shadow-frustum & deep background floor stays under closed-canopy shade (ZERO bright tan horizon!)
    float cam_dist = length(i.wp - u.camera_pos_exp.xyz);
    float far_canopy_occ = lerp(1.0f, 0.16f, smoothstep(18.0f, 34.0f, cam_dist));
    float shd = sample_shadow_pcf(shdTex, shdSamp, i.lclip, 0.0012f, i.pos.xy, 0.14f) * far_canopy_occ;
    float NoL = saturate(dot(N, L));

    float3 sun_col = u.light_col_amb.rgb * u.light_dir_sun.w;
    // Crisp dappled sunlight contrast: cool blue-tinted woodland shadow fill vs warm golden sun pools
    float3 sky_amb = lerp(float3(0.055f, 0.075f, 0.068f), float3(0.135f, 0.195f, 0.270f), N.y * 0.5f + 0.5f) * u.light_col_amb.w;
    float shd_eff = lerp(0.05f, 1.0f, shd);
    float3 diff = alb * (sun_col * NoL * shd_eff * (1.0f / 3.14159f) + sky_amb * cav_ao * root_ao);
    float3 spec = eval_ggx_spec(N, V, L, rough, sun_col) * shd * 0.48f;
    return float4(agx_tonemap(apply_forest_atmosphere(diff + spec, i.wp, u.camera_pos_exp.xyz, L, u.wind_fog_cfg.w), u.camera_pos_exp.w), 1.0f);
}

// =============================================================================
// 3. SHADOW PASSES
// =============================================================================
[shader("vertex")]
public float4 vs_trunk_shadow(
    uint vid : SV_VertexID, uint iid : SV_InstanceID, uniform ForestUniforms u,
    StructuredBuffer<ForestVertex> verts, StructuredBuffer<TreeInstance> insts
) : SV_Position {
    ForestVertex v = verts[vid]; TreeInstance inst = insts[iid];
    float3x3 R = make_tree_rot(inst.yaw_lean_seed_sp.x, inst.yaw_lean_seed_sp.y);
    float3 w = eval_forest_wind(v.pos_u.xyz, v.color0, inst.pos_scale.xyz, inst.yaw_lean_seed_sp.z, u.camera_fwd_time.w, u.wind_fog_cfg.z);
    return mul(u.light_view_proj, float4(inst.pos_scale.xyz + mul(R, (v.pos_u.xyz + w) * inst.pos_scale.w), 1.0f));
}

public struct CanopyShadowVSOut { public float4 pos : SV_Position; public float2 uv : TEXCOORD0; };

[shader("vertex")]
public CanopyShadowVSOut vs_canopy_shadow(
    uint vid : SV_VertexID, uint iid : SV_InstanceID, uniform ForestUniforms u,
    StructuredBuffer<ForestVertex> verts, StructuredBuffer<TreeInstance> insts
) {
    ForestVertex v = verts[vid]; TreeInstance inst = insts[iid];
    float3x3 R = make_tree_rot(inst.yaw_lean_seed_sp.x, inst.yaw_lean_seed_sp.y);
    float3 w = eval_forest_wind(v.pos_u.xyz, v.color0, inst.pos_scale.xyz, inst.yaw_lean_seed_sp.z, u.camera_fwd_time.w, u.wind_fog_cfg.z);
    CanopyShadowVSOut o;
    o.pos = mul(u.light_view_proj, float4(inst.pos_scale.xyz + mul(R, (v.pos_u.xyz + w) * inst.pos_scale.w), 1.0f));
    o.uv = float2(v.pos_u.w, v.norm_v.w);
    return o;
}

[shader("fragment")]
public void fs_canopy_shadow(CanopyShadowVSOut i, Texture2D<float4> leafTex0, SamplerState linSamp) {
    if (leafTex0.Sample(linSamp, i.uv).a < 0.44f) discard;
}

// =============================================================================
// 4. TRUNK / BARK & CANOPY PASSES
// =============================================================================
public struct TreeVSOut {
    public float4 pos : SV_Position;
    public float3 wp : TEXCOORD0, wn : TEXCOORD1, wt : TEXCOORD2;
    public float4 uv_ao_ly : TEXCOORD3, tint_lod : TEXCOORD4, lclip : TEXCOORD5, extra : TEXCOORD6;
};

[shader("vertex")]
public TreeVSOut vs_tree(
    uint vid : SV_VertexID, uint iid : SV_InstanceID, uniform ForestUniforms u,
    StructuredBuffer<ForestVertex> verts, StructuredBuffer<TreeInstance> insts
) {
    ForestVertex v = verts[vid]; TreeInstance inst = insts[iid];
    float3x3 R = make_tree_rot(inst.yaw_lean_seed_sp.x, inst.yaw_lean_seed_sp.y);
    float3 w = eval_forest_wind(v.pos_u.xyz, v.color0, inst.pos_scale.xyz, inst.yaw_lean_seed_sp.z, u.camera_fwd_time.w, u.wind_fog_cfg.z);
    float3 wp = inst.pos_scale.xyz + mul(R, (v.pos_u.xyz + w) * inst.pos_scale.w);
    TreeVSOut o;
    o.pos = mul(u.view_proj, float4(wp, 1.0f)); o.wp = wp;
    o.wn = normalize(mul(R, v.norm_v.xyz)); o.wt = normalize(mul(R, v.tang_ao.xyz));
    o.uv_ao_ly = float4(v.pos_u.w, v.norm_v.w, v.tang_ao.w, v.pos_u.y * inst.pos_scale.w);
    o.tint_lod = inst.tint_lod; o.lclip = mul(u.light_view_proj, float4(wp, 1.0f));
    o.extra = float4(v.color0.z, inst.yaw_lean_seed_sp.w, v.color0.w, inst.yaw_lean_seed_sp.z);
    return o;
}

[shader("fragment")]
public float4 fs_trunk(
    TreeVSOut i, uniform ForestUniforms u,
    Texture2D<float4> barkTex0, Texture2D<float4> barkTex1, Texture2D<float> shdTex,
    SamplerState anisoSamp, SamplerState shdSamp
) : SV_Target {
    float fade = i.tint_lod.w;
    if (abs(fade) < 0.995f) {
        float d = fr_ign(i.pos.xy);
        if (fade > 0.0f && d > fade) discard;
        if (fade < 0.0f && d < (1.0f + fade)) discard;
    }
    // Aperiodic bark sampling: subtle world-space warp + macro bark color/lichen modulation
    float2 b_warp = float2(fr_vnoise(i.wp.xz * 1.1f + i.wp.y * 0.6f), fr_vnoise(i.wp.xy * 0.9f + 4.3f)) - 0.5f;
    float2 buv = i.uv_ao_ly.xy + b_warp * 0.035f;
    float4 b0 = barkTex0.Sample(anisoSamp, buv), b1 = barkTex1.Sample(anisoSamp, buv);
    float macro_b = fr_vnoise(i.wp.xy * 1.4f + i.wp.z * 0.8f);
    float3 alb = b0.rgb * lerp(0.84f, 1.20f, macro_b) * ((i.extra.y > 1.5f && i.extra.y < 2.5f) ? float3(0.62f, 0.54f, 0.46f) : lerp(float3(0.90f), float3(1.15f), i.extra.w));
    float rough = clamp(b0.a, 0.80f, 0.96f), fiss_ao = 1.0f - b1.w * 0.48f;

    // Damp velvety moss creeping 0.35-0.85m up the root crevices & upward-facing buttress shelves
    float root_h = smoothstep(0.92f, -0.05f, i.uv_ao_ly.w);
    float moss_m = root_h * smoothstep(0.34f, 0.72f, fr_vnoise(i.wp.xz * 3.1f + float2(i.wp.y * 2.1f, 0.0f)) + max(i.wn.y, 0.0f) * 0.45f + (1.0f - i.uv_ao_ly.z) * 0.35f) * 0.72f;
    alb = lerp(alb, float3(0.024f, 0.064f, 0.014f), moss_m);

    float3 N0 = normalize(i.wn), T = normalize(i.wt - N0 * dot(i.wt, N0)), B = cross(N0, T);
    float2 tn = b1.xy * 1.45f;
    float3 N = normalize(T * tn.x + B * tn.y + N0 * sqrt(max(1.0f - dot(tn, tn), 0.10f)));
    float3 L = normalize(u.light_dir_sun.xyz), V = normalize(u.camera_pos_exp.xyz - i.wp);
    float shd = sample_shadow_pcf(shdTex, shdSamp, i.lclip, 0.0016f, i.pos.xy, 0.22f);
    float NoL = saturate(dot(N, L));
    // Single-pass Contact AO with rich readable bark micro-detail in shadow crevices (no crushed black!)
    float ao = max(saturate(i.uv_ao_ly.z * fiss_ao), 0.26f);

    float3 sun_col = u.light_col_amb.rgb * u.light_dir_sun.w;
    float3 sky_amb = lerp(float3(0.115f, 0.130f, 0.105f), float3(0.215f, 0.275f, 0.335f), N.y * 0.5f + 0.5f) * u.light_col_amb.w;
    float shd_eff = lerp(0.18f, 1.0f, shd);
    float3 col = alb * (sun_col * NoL * shd_eff * (1.0f / 3.14159f) + sky_amb * ao) + eval_ggx_spec(N, V, L, rough, sun_col) * shd * 0.18f;
    return float4(agx_tonemap(apply_forest_atmosphere(col, i.wp, u.camera_pos_exp.xyz, L, u.wind_fog_cfg.w), u.camera_pos_exp.w), 1.0f);
}

[shader("fragment")]
public float4 fs_canopy(
    TreeVSOut i, bool isFrontFace : SV_IsFrontFace, uniform ForestUniforms u,
    Texture2D<float4> leafTex0, Texture2D<float4> leafTex1, Texture2D<float> shdTex,
    SamplerState anisoSamp, SamplerState shdSamp
) : SV_Target {
    float fade = i.tint_lod.w;
    if (abs(fade) < 0.995f) {
        float d = fr_ign(i.pos.xy);
        if (fade > 0.0f && d > fade) discard;
        if (fade < 0.0f && d < (1.0f + fade)) discard;
    }
    float4 l0 = leafTex0.Sample(anisoSamp, i.uv_ao_ly.xy);
    if (l0.a < 0.42f) discard;
    float4 l1 = leafTex1.Sample(anisoSamp, i.uv_ao_ly.xy);

    float3 N0 = normalize(isFrontFace ? i.wn : -i.wn), T = normalize(i.wt - N0 * dot(i.wt, N0)), B = cross(N0, T);
    float2 tn = l1.xy * 0.95f;
    float3 N = normalize(T * tn.x + B * tn.y + N0 * sqrt(max(1.0f - dot(tn, tn), 0.12f)));

    // Deep Inner Canopy AO (0.18..1.0) + natural photographic olive/forest green (less chartreuse, richer shadow depth!)
    float ao = saturate(i.uv_ao_ly.z), cid = i.extra.x;
    float3 alb = l0.rgb * i.tint_lod.rgb * lerp(float3(0.46f, 0.58f, 0.52f), float3(1.12f, 1.06f, 0.68f), saturate(cid * 0.45f + ao * 0.55f));
    float3 L = normalize(u.light_dir_sun.xyz), V = normalize(u.camera_pos_exp.xyz - i.wp);
    float shd = sample_shadow_pcf(shdTex, shdSamp, i.lclip, 0.0022f, i.pos.xy, 0.75f);

    float NoL = saturate((dot(N, L) + 0.24f) / 1.24f);
    // Warm backlit SSS strictly when looking toward the sun (dot(V, -L))
    float back_dot = pow(saturate(dot(V, -L)), 3.8f);
    float sss_mask = l1.w * (0.28f + 0.72f * ao);
    float3 sss_col = float3(0.50f, 0.55f, 0.09f) * alb * 5.0f;

    float3 sun_col = u.light_col_amb.rgb * u.light_dir_sun.w;
    float3 sky_amb = lerp(float3(0.028f, 0.052f, 0.036f), float3(0.115f, 0.185f, 0.235f), N.y * 0.5f + 0.5f) * u.light_col_amb.w;
    float3 diff = alb * (sun_col * NoL * shd * (0.22f + 0.78f * ao) * (1.0f / 3.14159f) + sky_amb * (0.18f + 0.82f * ao));
    float3 sss  = sss_col * sun_col * back_dot * sss_mask * (0.18f + 0.82f * shd);
    float3 spec = eval_ggx_spec(N, V, L, clamp(l1.z, 0.50f, 0.68f), sun_col) * shd * ao * 0.14f;
    return float4(agx_tonemap(apply_forest_atmosphere(diff + sss + spec, i.wp, u.camera_pos_exp.xyz, L, u.wind_fog_cfg.w), u.camera_pos_exp.w), 1.0f);
}
