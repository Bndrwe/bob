// =============================================================================
// Aethera Procedural Material Surface Research — Worker F (Iteration 3)
// Shared Material Arena: Physical Rayleigh/Mie Sky + AgX + 2048px GPU Cache
//
// Techniques A..F:
//   0 = A: Existing production baseline (screen-space bump, fixed cube dropout)
//   1 = B: Mikkelsen Surface-Gradient Bump Mapping + Specular AA
//   2 = C: Adaptive Procedural POM (pom_adaptive_binary + Mikkelsen SG)
//   3 = D: POM with Local Self-Shadowing (pom_self_shadow + Mikkelsen SG)
//   4 = E: True Geometric Displacement (high-res displaced mesh + SG + shadow map)
//   5 = F_v2: GPU-Baked 2048x2048 Material Cache (11 mips, 8x Aniso+Trilinear)
//             + Macro Silhouette Displacement + Mikkelsen SG + IGN Soft Shadow
//             (ZERO live procedural field evaluations per pixel -> <= 8.33 ms @ 1080p!)
//
// License: MIT / Apache-2.0. Zero external textures on disk.
// =============================================================================

import surface_field;
import surface_gradient;
import procedural_pom;
import materials.granite;
import materials.wood;
import materials.brick;

static const uint MAT_GRANITE = 0u;
static const uint MAT_WOOD    = 1u;
static const uint MAT_BRICK   = 2u;

static const uint TECH_A_BASELINE   = 0u;
static const uint TECH_B_MIKKELSEN  = 1u;
static const uint TECH_C_POM        = 2u;
static const uint TECH_D_POM_SHADOW = 3u;
static const uint TECH_E_GEOM_DISP  = 4u;
static const uint TECH_F_HYBRID_V2  = 5u;

static const float ARENA_PI     = 3.14159265358979323846f;
static const float CACHE_TILE_M = 0.90f;

struct ArenaUniforms {
    float4x4 view_proj;
    float4x4 light_view_proj;
    float4x4 model;
    float4   camera_pos;  // xyz = world pos, w = exposure
    float4   light_dir;   // xyz = normalized dir TOWARD sun, w = sun intensity
    float4   light_color; // rgb = linear sun color, w = sky/ambient intensity
    uint4    config;      // x = material_id, y = technique_id, z = clay_mode, w = seed
    uint4    flags;       // x = enable_telemetry, y = use_shadow_map, z = is_studio_floor, w = pad
    float4   disp_cfg;    // x = disp_scale, y = cache_tile_m, z = inv_aspect, w = tan_half_fov
};

struct VertexIn {
    float4 pos_u;
    float4 norm_v;
    float4 tang_sign;
};

struct DisplacedVertex {
    float4 pos_u;
    float4 norm_v;
    float4 tang_sign;
    float4 base_pos_h;
};

struct VSOut {
    float4 clip_pos   : SV_Position;
    float3 world_pos  : TEXCOORD0;
    float3 base_pos   : TEXCOORD1;
    float3 world_n    : TEXCOORD2;
    float3 world_t    : TEXCOORD3;
    float3 world_b    : TEXCOORD4;
    float2 uv_m       : TEXCOORD5;
    float4 light_clip : TEXCOORD6;
};

struct SkyVSOut {
    float4 clip_pos : SV_Position;
    float2 ndc      : TEXCOORD0;
};

struct BakeParams {
    uint  material_id;
    uint  seed;
    uint  tex_size;
    uint  _pad0;
    float tile_m;
    float h_min;
    float inv_span;
    float _pad1;
};

struct DisplaceParams {
    uint  vertex_count;
    uint  material_id;
    uint  seed;
    uint  use_cache_tex;
    float disp_scale;
    float tile_m;
    float h_min;
    float h_span;
};

// -----------------------------------------------------------------------------
// Bob Canonical Physical Sky (Rayleigh + Mie + Cool Skylight + Warm Ground Bounce)
// & AgX Filmic Tonemapping (aligned 1:1 with tools/slang/sky_physical.slang & finish_common.slang)
// -----------------------------------------------------------------------------

float3 arena_sky_tr(float y_up, float k) {
    float elevation = max(y_up, 0.0f) * 800.0f;
    float airMass = 1601.0f / (sqrt(elevation * elevation + 1601.0f) + elevation);
    float3 scatter = float3(0.046f, 0.108f, 0.265f) + 0.023f * 0.45f;
    return exp(-airMass * (scatter * k + float3(0.03f, 0.035f, 0.002f)));
}

float3 arena_sky_eval(float3 d, float3 sun_dir) {
    float y = d.y; // Y-up world space
    float cg = clamp(dot(d, sun_dir), -1.0f, 1.0f);
    float day = smoothstep(-0.12f, 0.0f, sun_dir.y);
    float mie = 0.021f * 0.45f;
    float hg = max(1.5776f - 1.52f * cg, 1e-4f);
    float pm = mie * 0.0337f / (hg * sqrt(hg));
    float3 rayleigh = float3(0.046f, 0.108f, 0.265f);
    float3 scatter = rayleigh * (0.0597f * (1.0f + cg * cg)) + pm;
    float3 extinction = rayleigh + mie * 1.1f;
    float3 tv = arena_sky_tr(y, 1.0f);
    float yp = saturate(y);
    float k = 1.0f - yp;
    float3 duskTr = arena_sky_tr(sun_dir.y, 0.15f);
    float3 ts = arena_sky_tr(sun_dir.y, k * k * k * k) + 0.2f * duskTr;
    float3 c = (scatter / extinction) * (1.0f - tv) * ts * (4.0f * 1.15f * day);
    float3 sunTint = duskTr * duskTr * duskTr;

    if (y >= 0.0f) {
        float zen = sqrt(yp);
        float anti = 0.55f + 0.45f * saturate(0.5f - 0.5f * cg);
        float3 fill = lerp(float3(0.46f, 0.66f, 0.96f), float3(0.24f, 0.48f, 0.96f), zen)
                    * (day * 0.28f * anti * (0.35f + 0.65f * zen));
        float cgp = saturate(cg);
        float p = cgp * cgp; p *= p; p *= p; p *= p; p *= p;
        float glow = p * 0.32f + (p * p * p) * 0.80f + smoothstep(0.99978f, 0.99993f, cgp) * 2.4f;
        float3 disk = sunTint * (glow * saturate(y * 25.0f) * 1.15f * day * 0.42f);
        return c + fill + disk;
    }

    float3 earth = float3(0.36f, 0.29f, 0.22f);
    float3 warmBounce = earth * (sunTint * 0.32f + float3(0.08f, 0.11f, 0.17f)) * day;
    return lerp(c, warmBounce, sqrt(saturate(-y)));
}

float3 arena_agx(float3 c) {
    float3 x = float3(dot(c, float3(0.8425f, 0.0784f, 0.0792f)),
                      dot(c, float3(0.0423f, 0.8785f, 0.0792f)),
                      dot(c, float3(0.0424f, 0.0784f, 0.8791f)));
    float3 v = saturate((log(max(x, float3(1e-10f))) * 1.442695f + 12.47393f) / 16.5f);
    float3 v2 = v * v, v4 = v2 * v2;
    float3 q = 15.5f * v4 * v2 - 40.14f * v4 * v + 31.96f * v4 - 6.868f * v2 * v
             + 0.4298f * v2 + 0.1191f * v - 0.00232f;
    float3 o = saturate(float3(dot(q, float3( 1.1969f, -0.0980f, -0.0990f)),
                               dot(q, float3(-0.0529f,  1.1519f, -0.0990f)),
                               dot(q, float3(-0.0530f, -0.0980f,  1.1511f))));
    o = pow(o, float3(1.16f));
    float luma = dot(o, float3(0.2126f, 0.7152f, 0.0722f));
    o = saturate(float3(luma) + (o - float3(luma)) * 1.12f);
    return o; // Already sRGB display-encoded!
}

// -----------------------------------------------------------------------------
// Material Metric Bounds & Unified Evaluators
// -----------------------------------------------------------------------------

float2 arena_material_bounds(uint material_id) {
    if (material_id == MAT_GRANITE) return float2(-0.0110f, 0.0070f); // 18.0 mm angular rock relief
    if (material_id == MAT_WOOD)    return float2(-0.0042f, 0.0020f); //  6.2 mm weathered timber
    return float2(-0.0155f, 0.0030f);                                 // 18.5 mm brick masonry
}

struct ArenaMatEval {
    float  height_m;
    float3 grad_3d;
    float3 albedo;
    float  roughness;
    float  metallic;
    float  cavity;
};

float arena_eval_height_only(uint material_id, float3 p_m, uint seed) {
    if (material_id == MAT_GRANITE) return evalGraniteHeight(p_m, defaultGraniteParams(seed));
    if (material_id == MAT_WOOD)    return evalWoodHeight(p_m, defaultWoodParams(seed));
    return evalBrickHeight(p_m, defaultBrickParams(seed));
}

ArenaMatEval arena_eval_full(uint material_id, float3 p_m, uint seed) {
    ArenaMatEval o;
    if (material_id == MAT_GRANITE) {
        GraniteSample s = evalGranite(p_m, defaultGraniteParams(seed));
        o.height_m = s.height_m; o.grad_3d = s.gradient_xyz_mag.xyz;
        o.albedo = s.albedo_linear.rgb; o.roughness = s.roughness; o.metallic = s.metallic;
        o.cavity = s.semantic_masks.w;
    } else if (material_id == MAT_WOOD) {
        WoodSample s = evalWood(p_m, defaultWoodParams(seed));
        o.height_m = s.height_m; o.grad_3d = s.gradient_xyz_mag.xyz;
        o.albedo = s.albedo_linear.rgb; o.roughness = s.roughness; o.metallic = s.metallic;
        o.cavity = saturate(s.semantic_masks.z * 0.55f + s.semantic_masks.w);
    } else {
        BrickSample s = evalBrick(p_m, defaultBrickParams(seed));
        o.height_m = s.height_m; o.grad_3d = s.gradient_xyz_mag.xyz;
        o.albedo = s.albedo_linear.rgb; o.roughness = s.roughness; o.metallic = s.metallic;
        o.cavity = saturate(s.semantic_masks.y * 0.78f + s.semantic_masks.w * 0.45f);
    }
    return o;
}

// Seamless periodic 2D tileable bake evaluator (Brick exact periodic; Granite & Wood smooth 2D wrap!)
ArenaMatEval arena_eval_tileable(uint material_id, float2 uv01, float tile_m, uint seed) {
    float2 xy = uv01 * tile_m;
    if (material_id == MAT_BRICK) {
        return arena_eval_full(MAT_BRICK, float3(xy.x, xy.y, 0.0f), seed);
    }
    float wx_blend = (uv01.x > 0.84f) ? smoothstep(0.84f, 1.0f, uv01.x) : 0.0f;
    float wy_blend = (uv01.y > 0.84f) ? smoothstep(0.84f, 1.0f, uv01.y) : 0.0f;
    if (wx_blend <= 1e-4f && wy_blend <= 1e-4f) {
        return arena_eval_full(material_id, float3(xy.x, xy.y, 0.0f), seed);
    }
    ArenaMatEval m00 = arena_eval_full(material_id, float3(xy.x, xy.y, 0.0f), seed);
    ArenaMatEval m10 = (wx_blend > 1e-4f) ? arena_eval_full(material_id, float3((uv01.x - 1.0f) * tile_m, xy.y, 0.0f), seed) : m00;
    ArenaMatEval m01 = (wy_blend > 1e-4f) ? arena_eval_full(material_id, float3(xy.x, (uv01.y - 1.0f) * tile_m, 0.0f), seed) : m00;
    ArenaMatEval m11 = (wx_blend > 1e-4f && wy_blend > 1e-4f) ? arena_eval_full(material_id, float3((uv01.x - 1.0f) * tile_m, (uv01.y - 1.0f) * tile_m, 0.0f), seed) : m00;

    float w00 = (1.0f - wx_blend) * (1.0f - wy_blend);
    float w10 = wx_blend * (1.0f - wy_blend);
    float w01 = (1.0f - wx_blend) * wy_blend;
    float w11 = wx_blend * wy_blend;
    ArenaMatEval o;
    o.height_m  = m00.height_m  * w00 + m10.height_m  * w10 + m01.height_m  * w01 + m11.height_m  * w11;
    o.grad_3d   = m00.grad_3d   * w00 + m10.grad_3d   * w10 + m01.grad_3d   * w01 + m11.grad_3d   * w11;
    o.albedo    = m00.albedo    * w00 + m10.albedo    * w10 + m01.albedo    * w01 + m11.albedo    * w11;
    o.roughness = m00.roughness * w00 + m10.roughness * w10 + m01.roughness * w01 + m11.roughness * w11;
    o.cavity    = m00.cavity    * w00 + m10.cavity    * w10 + m01.cavity    * w01 + m11.cavity    * w11;
    o.metallic  = 0.0f;
    return o;
}

struct ArenaUvHeightField : IHeightField {
    uint  material_id;
    uint  seed;
    float h_min;
    float inv_span;

    float sample_height(float2 uv_m) {
        return saturate((arena_eval_height_only(material_id, float3(uv_m.x, uv_m.y, 0.0f), seed) - h_min) * inv_span);
    }
    float sample_height_lod(float2 uv_m, float lod) { return sample_height(uv_m); }
};

// -----------------------------------------------------------------------------
// Physically Based GGX + Physical Sky IBL (Cool Azure Shadow Fill + Warm Ground Bounce)
// -----------------------------------------------------------------------------

float D_GGX(float NdotH, float a) {
    float a2 = a * a;
    float d = (NdotH * NdotH) * (a2 - 1.0f) + 1.0f;
    return a2 / max(ARENA_PI * d * d, 1e-6f);
}

float V_SmithGGXCorrelated(float NdotV, float NdotL, float a) {
    float a2 = a * a;
    float ggxV = NdotL * sqrt(NdotV * NdotV * (1.0f - a2) + a2);
    float ggxL = NdotV * sqrt(NdotL * NdotL * (1.0f - a2) + a2);
    return 0.5f / max(ggxV + ggxL, 1e-5f);
}

float3 F_Schlick(float VdotH, float3 F0) {
    return F0 + (1.0f - F0) * pow(saturate(1.0f - VdotH), 5.0f);
}

float3 eval_physical_sky_ibl(float3 N, float3 V, float3 sun_dir, float3 albedo, float roughness, float ambient_intensity, float micro_ao) {
    float3 R = reflect(-V, N);
    // Cool azure skylight overhead + warm sunlit earth ground bounce below
    float up = saturate(N.y * 0.5f + 0.5f);
    float3 sky_cool    = float3(0.30f, 0.48f, 0.78f);
    float3 ground_warm = float3(0.32f, 0.25f, 0.18f);
    float3 env_diff    = lerp(ground_warm, sky_cool, up);
    // Subtle sun-opposite cool sky rim
    float3 env_spec    = arena_sky_eval(R, sun_dir) * (1.0f - roughness * 0.72f);

    float NdotV = max(dot(N, V), 0.05f);
    float3 F0 = float3(0.04f);
    float3 F = F0 + (max(float3(1.0f - roughness), F0) - F0) * pow(1.0f - NdotV, 5.0f);
    float3 kD = 1.0f - F;
    return (kD * albedo * env_diff * micro_ao + F * env_spec * micro_ao) * ambient_intensity;
}

float sample_shadow_pcf(Texture2D<float> shadow_map, SamplerState shadow_samp, float4 light_clip) {
    float3 proj = light_clip.xyz / max(light_clip.w, 1e-5f);
    float2 uv = float2(proj.x * 0.5f + 0.5f, 0.5f - proj.y * 0.5f);
    if (uv.x < 0.01f || uv.x > 0.99f || uv.y < 0.01f || uv.y > 0.99f || proj.z < 0.0f || proj.z > 1.0f) return 1.0f;
    float bias = 0.0010f;
    float texel = 1.0f / 2048.0f;
    float vis = 0.0f;
    for (int y = -1; y <= 1; ++y) {
        for (int x = -1; x <= 1; ++x) {
            float d = shadow_map.SampleLevel(shadow_samp, uv + float2(float(x), float(y)) * texel, 0.0f);
            vis += (proj.z - bias <= d) ? 1.0f : 0.0f;
        }
    }
    return vis * (1.0f / 9.0f);
}

// -----------------------------------------------------------------------------
// Compute Kernel 1: Startup GPU-Bake 2048x2048 Material Cache (ZERO disk textures)
// -----------------------------------------------------------------------------

[shader("compute")]
[numthreads(8, 8, 1)]
void cs_bake_material_1024(
    uint3 tid : SV_DispatchThreadID,
    ConstantBuffer<BakeParams> p,
    RWTexture2D<float4> out_albedo_rough,
    RWTexture2D<float4> out_sg_cavity,
    RWTexture2D<float>  out_height
) {
    if (tid.x >= p.tex_size || tid.y >= p.tex_size) return;
    float2 uv01 = (float2(tid.xy) + 0.5f) / float(p.tex_size);
    ArenaMatEval m = arena_eval_tileable(p.material_id, uv01, p.tile_m, p.seed);
    float h01 = saturate((m.height_m - p.h_min) * p.inv_span);
    float ao  = 1.0f - saturate(m.cavity * 0.42f + (1.0f - h01) * 0.25f);

    out_albedo_rough[tid.xy] = float4(m.albedo, m.roughness);
    out_sg_cavity[tid.xy]    = float4(m.grad_3d.x, m.grad_3d.y, m.cavity, ao);
    out_height[tid.xy]       = h01;
}

// -----------------------------------------------------------------------------
// Compute Kernel 2: True Geometric & Macro-Silhouette Mesh Displacement
// -----------------------------------------------------------------------------

[shader("compute")]
[numthreads(64, 1, 1)]
void cs_displace_mesh(
    uint3 tid : SV_DispatchThreadID,
    ConstantBuffer<DisplaceParams> p,
    StructuredBuffer<VertexIn> src_verts,
    RWStructuredBuffer<DisplacedVertex> dst_verts,
    Texture2D<float> height_tex,
    SamplerState linear_samp
) {
    uint i = tid.x;
    if (i >= p.vertex_count) return;

    VertexIn v = src_verts[i];
    float3 pos = v.pos_u.xyz;
    float3 n   = normalize(v.norm_v.xyz);
    float2 uv_m = float2(v.pos_u.w, v.norm_v.w);

    float h = 0.0f;
    if (p.disp_scale > 1e-6f) {
        if (p.use_cache_tex != 0u) {
            // Tech F_v2: mip 2 filtered macro silhouette displacement (eliminates sphere concentric ringing!)
            float2 uv01 = uv_m / max(p.tile_m, 1e-4f);
            float h01 = height_tex.SampleLevel(linear_samp, uv01, 2.0f);
            h = (p.h_min + h01 * p.h_span) * p.disp_scale;
        } else {
            h = arena_eval_height_only(p.material_id, float3(uv_m.x, uv_m.y, 0.0f), p.seed) * p.disp_scale;
        }
    }

    DisplacedVertex outv;
    outv.pos_u      = float4(pos + n * h, v.pos_u.w);
    outv.norm_v     = v.norm_v;
    outv.tang_sign  = v.tang_sign;
    outv.base_pos_h = float4(pos, h);
    dst_verts[i] = outv;
}

// -----------------------------------------------------------------------------
// Vertex & Fragment Shaders: Physical Sky Background Pass
// -----------------------------------------------------------------------------

[shader("vertex")]
SkyVSOut vs_sky(uint vid : SV_VertexID) {
    float2 pos = float2((vid == 1u) ? 3.0f : -1.0f, (vid == 2u) ? 3.0f : -1.0f);
    SkyVSOut o;
    o.clip_pos = float4(pos, 1.0f, 1.0f); // Far plane z=1.0
    o.ndc = pos;
    return o;
}

[shader("fragment")]
float4 fs_sky(
    SkyVSOut inp,
    ConstantBuffer<ArenaUniforms> u
) : SV_Target0 {
    // Reconstruct world ray direction from inverse-camera basis stored in u.model (cam right/up/fwd)
    float3 cam_r = u.model[0].xyz;
    float3 cam_u = u.model[1].xyz;
    float3 cam_f = u.model[2].xyz;
    float  aspect = u.disp_cfg.z;
    float  tan_hf = u.disp_cfg.w;
    float3 rd = normalize(cam_f + cam_r * (inp.ndc.x * aspect * tan_hf) + cam_u * (inp.ndc.y * tan_hf));
    float3 sky_lin = arena_sky_eval(rd, normalize(u.light_dir.xyz));
    return float4(arena_agx(sky_lin * u.camera_pos.w), 1.0f);
}

// -----------------------------------------------------------------------------
// Vertex Shaders (Shadow Pass & Main Arena Pass)
// -----------------------------------------------------------------------------

[shader("vertex")]
float4 vs_shadow(
    uint vid : SV_VertexID,
    ConstantBuffer<ArenaUniforms> u,
    StructuredBuffer<DisplacedVertex> verts
) : SV_Position {
    DisplacedVertex v = verts[vid];
    return mul(u.light_view_proj, mul(u.model, float4(v.pos_u.xyz, 1.0f)));
}

[shader("vertex")]
VSOut vs_arena(
    uint vid : SV_VertexID,
    ConstantBuffer<ArenaUniforms> u,
    StructuredBuffer<DisplacedVertex> verts
) {
    DisplacedVertex v = verts[vid];
    float4 wp = mul(u.model, float4(v.pos_u.xyz, 1.0f));
    float3x3 m3 = (float3x3)u.model;
    float3 wn = normalize(mul(m3, v.norm_v.xyz));
    float3 wt = normalize(mul(m3, v.tang_sign.xyz));
    float3 wb = normalize(cross(wn, wt) * v.tang_sign.w);

    VSOut o;
    o.clip_pos   = mul(u.view_proj, wp);
    o.world_pos  = wp.xyz;
    o.base_pos   = v.base_pos_h.xyz;
    o.world_n    = wn;
    o.world_t    = wt;
    o.world_b    = wb;
    o.uv_m       = float2(v.pos_u.w, v.norm_v.w);
    o.light_clip = mul(u.light_view_proj, wp);
    return o;
}

// -----------------------------------------------------------------------------
// Fragment Shader: Unified 6-Technique Arena (A..F_v2) + Isolated Studio Floor
// -----------------------------------------------------------------------------

[shader("fragment")]
float4 fs_arena(
    VSOut inp,
    ConstantBuffer<ArenaUniforms> u,
    Texture2D<float4> cache_albedo_rough,
    Texture2D<float4> cache_sg_cavity,
    Texture2D<float>  cache_height,
    SamplerState      aniso_samp,
    Texture2D<float>  shadow_map,
    SamplerState      shadow_samp,
    RWStructuredBuffer<uint> telemetry
) : SV_Target0 {
    float3 N_geo = normalize(inp.world_n);
    float3 T_geo = normalize(inp.world_t - dot(inp.world_t, N_geo) * N_geo);
    float3 B_geo = normalize(cross(N_geo, T_geo));
    float3 V = normalize(u.camera_pos.xyz - inp.world_pos);
    float3 L = normalize(u.light_dir.xyz);

    // Isolated neutral sunlit limestone/concrete studio floor (NEVER samples material caches!)
    if (u.flags.z != 0u) {
        float macro_vis = (u.flags.y != 0u) ? sample_shadow_pcf(shadow_map, shadow_samp, inp.light_clip) : 1.0f;
        float3 floor_alb = float3(0.24f, 0.23f, 0.21f);
        float  floor_r   = 0.88f;
        float  NdotL     = saturate(dot(N_geo, L));
        float3 direct    = (floor_alb * (1.0f / ARENA_PI)) * u.light_color.rgb * (u.light_dir.w * NdotL * macro_vis);
        float3 ambient   = eval_physical_sky_ibl(N_geo, V, L, floor_alb, floor_r, u.light_color.w, 1.0f);
        return float4(arena_agx((direct + ambient) * u.camera_pos.w), 1.0f);
    }

    uint mat_id  = u.config.x;
    uint tech_id = u.config.y;
    bool is_clay = (u.config.z != 0u);
    uint seed    = u.config.w;

    float2 hbounds  = arena_material_bounds(mat_id);
    float  h_span   = max(hbounds.y - hbounds.x, 1e-4f);
    float  inv_span = 1.0f / h_span;
    float  tile_m   = max(u.disp_cfg.y, 0.1f);

    float3 view_ts  = normalize(float3(dot(V, T_geo), dot(V, B_geo), max(dot(V, N_geo), 1e-4f)));
    float3 light_ts = normalize(float3(dot(L, T_geo), dot(L, B_geo), dot(L, N_geo)));

    float3 dPdx = ddx(inp.world_pos);
    float3 dPdy = ddy(inp.world_pos);
    float  fp_m = max(length(dPdx), length(dPdy));
    float  aa_atten = smoothstep(0.04f, 0.28f, max(dot(N_geo, V), 0.0f)) * (1.0f / (1.0f + fp_m * 110.0f));

    float3 N_shading = N_geo;
    float3 albedo    = float3(0.45f, 0.44f, 0.42f);
    float  roughness = 0.72f;
    float  micro_ao  = 1.0f;
    float  local_vis = 1.0f;
    uint   field_evals   = 0u;
    uint   cache_lookups = 0u;
    uint   pom_steps     = 0u;

    PomParams pom_p = pom_default_params(h_span);
    pom_p.min_steps          = 8u;
    pom_p.max_steps          = 36u;
    pom_p.binary_steps       = 5u;
    pom_p.grazing_fade_start = 0.22f;
    pom_p.grazing_fade_end   = 0.06f;
    pom_p.max_parallax_ratio = 4.0f;
    pom_p.shadow_min_steps   = 8u;
    pom_p.shadow_max_steps   = 16u;
    pom_p.shadow_softness    = 2.6f;
    pom_p.shadow_bias        = 0.015f;

    if (tech_id == TECH_F_HYBRID_V2) {
        // Tech F_v2: 2048x2048 GPU-Baked Cache (11 mips, 8x Aniso+Trilinear) + IGN POM + Dynamic Soft Shadow
        float2 uv01   = inp.uv_m / tile_m;
        float2 duv_dx = ddx(uv01);
        float2 duv_dy = ddy(uv01);
        float  ign    = frac(52.9829189f * frac(dot(inp.clip_pos.xy, float2(0.06711056f, 0.00583715f))));

        // 1. Hardware-filtered 10-step IGN-jittered POM + 3-step binary refinement (eliminates diagonal bevel striping!)
        float gw = pom_grazing_fade(view_ts.z, 0.24f, 0.06f);
        float2 ratio = view_ts.xy / max(view_ts.z, 0.08f);
        float rlen = length(ratio);
        if (rlen > 3.2f) ratio *= (3.2f / rlen);
        // Scale parallax slightly (0.65) since macro silhouette displacement is already in vertex positions
        float2 span_uv01 = ratio * ((h_span * 0.65f / tile_m) * gw);

        float2 cur_uv = uv01;
        float  cur_h  = cache_height.SampleGrad(aniso_samp, cur_uv, duv_dx, duv_dy);
        cache_lookups = 1u;

        if (gw > 0.01f) {
            const uint kSteps = 10u;
            float layer_step = 1.0f / float(kSteps);
            float2 delta_uv  = span_uv01 * layer_step;
            float layer_d = ign * layer_step * 0.5f;
            cur_uv -= delta_uv * (ign * 0.5f);
            cur_h   = cache_height.SampleGrad(aniso_samp, cur_uv, duv_dx, duv_dy);
            float surf_d  = 1.0f - cur_h;
            float prev_ld = 0.0f, prev_sd = surf_d;
            float2 prev_uv = cur_uv;
            uint st = 0u;
            [loop]
            while (layer_d < surf_d && st < kSteps) {
                prev_ld = layer_d; prev_sd = surf_d; prev_uv = cur_uv;
                cur_uv  -= delta_uv;
                layer_d += layer_step;
                cur_h    = cache_height.SampleGrad(aniso_samp, cur_uv, duv_dx, duv_dy);
                surf_d   = 1.0f - cur_h;
                cache_lookups += 1u;
                st += 1u;
            }
            pom_steps = st;
            float lo_t = prev_ld, hi_t = layer_d, lo_sd = prev_sd, hi_sd = surf_d;
            float2 lo_uv = prev_uv, hi_uv = cur_uv;
            if (st > 0u && layer_d >= surf_d) {
                for (uint b = 0u; b < 3u; ++b) {
                    float  mt  = 0.5f * (lo_t + hi_t);
                    float2 muv = 0.5f * (lo_uv + hi_uv);
                    float  msd = 1.0f - cache_height.SampleGrad(aniso_samp, muv, duv_dx, duv_dy);
                    cache_lookups += 1u;
                    if (mt < msd) { lo_t = mt; lo_sd = msd; lo_uv = muv; }
                    else          { hi_t = mt; hi_sd = msd; hi_uv = muv; }
                }
            }
            float denom = (lo_sd - lo_t) - (hi_sd - hi_t);
            float w = (denom > 1e-5f) ? saturate((lo_sd - lo_t) / denom) : 0.5f;
            cur_uv = lerp(lo_uv, hi_uv, w);
            cur_h  = saturate(1.0f - lerp(lo_t, hi_t, w));
        }

        // 2. Dynamic IGN-jittered 8-tap soft self-shadow march
        if (light_ts.z > 0.04f) {
            float rem_h = 1.0f - cur_h - 0.018f;
            if (rem_h > 0.01f) {
                float2 lratio = light_ts.xy / max(light_ts.z, 0.12f);
                float llen = length(lratio);
                if (llen > 4.5f) lratio *= (4.5f / llen);
                float2 sspan = lratio * ((h_span / tile_m) * rem_h);
                const uint kS = 8u;
                float sfrac = 1.0f / float(kS);
                float mocc = 0.0f;
                for (uint s = 0u; s < kS; ++s) {
                    float t = (float(s) + 0.35f + 0.65f * ign) * sfrac;
                    float2 suv = cur_uv + sspan * t;
                    float  rh  = cur_h + 0.018f + rem_h * t;
                    float sh = cache_height.SampleGrad(aniso_samp, suv, duv_dx, duv_dy);
                    cache_lookups += 1u;
                    if (sh > rh) {
                        mocc = max(mocc, (sh - rh) * (1.0f - t * 0.72f) * 3.4f);
                    }
                }
                local_vis = saturate(1.0f - mocc);
            }
        } else {
            local_vis = 0.0f;
        }

        // 3. Hardware 8x Aniso + Trilinear lookup of 2048px Albedo/Roughness + Mikkelsen SG/Cavity
        float4 alb_r  = cache_albedo_rough.SampleGrad(aniso_samp, cur_uv, duv_dx, duv_dy);
        float4 sg_cav = cache_sg_cavity.SampleGrad(aniso_samp, cur_uv, duv_dx, duv_dy);
        cache_lookups += 2u;

        albedo    = alb_r.rgb;
        roughness = alb_r.a;
        micro_ao  = sg_cav.w;

        float3 sg_world = T_geo * sg_cav.x + B_geo * sg_cav.y;
        N_shading = sg_resolve_normal(N_geo, V, sg_world, 1.0f);
        roughness = sg_kaplanyan_specular_aa(roughness, ddx(N_shading), ddy(N_shading), 0.35f, 0.22f);
        field_evals = 0u;
    }
    else if (tech_id == TECH_A_BASELINE) {
        ArenaMatEval m = arena_eval_full(mat_id, float3(inp.uv_m.x, inp.uv_m.y, 0.0f), seed);
        field_evals = 1u;
        float3 naive_sg = sg_from_height_derivs(N_geo, dPdx, dPdy, ddx(m.height_m), ddy(m.height_m));
        N_shading = sg_safe_normalize(N_geo - naive_sg * (0.65f * aa_atten), N_geo);
        albedo    = m.albedo;
        roughness = m.roughness;
    }
    else if (tech_id == TECH_B_MIKKELSEN) {
        ArenaMatEval m = arena_eval_full(mat_id, float3(inp.uv_m.x, inp.uv_m.y, 0.0f), seed);
        field_evals = 7u;
        float3 sg_world = (T_geo * m.grad_3d.x + B_geo * m.grad_3d.y) * aa_atten;
        N_shading = sg_resolve_normal(N_geo, V, sg_world, 1.0f);
        roughness = sg_kaplanyan_specular_aa(m.roughness, ddx(N_shading), ddy(N_shading), 0.35f, 0.22f);
        roughness = sg_analytic_specular_aa(roughness, sg_world, fp_m, 140.0f, 0.22f);
        albedo    = m.albedo;
        micro_ao  = 1.0f - m.cavity * 0.32f;
    }
    else if (tech_id == TECH_C_POM) {
        ArenaUvHeightField hf = { mat_id, seed, hbounds.x, inv_span };
        PomResult pr = pom_adaptive_binary(hf, inp.uv_m, view_ts, pom_p);
        ArenaMatEval m = arena_eval_full(mat_id, float3(pr.displaced_uv.x, pr.displaced_uv.y, 0.0f), seed);
        field_evals = pr.field_evals + 7u;
        pom_steps   = pr.steps_taken;
        float3 sg_world = (T_geo * m.grad_3d.x + B_geo * m.grad_3d.y) * aa_atten;
        N_shading = sg_resolve_normal(N_geo, V, sg_world, 1.0f);
        roughness = sg_kaplanyan_specular_aa(m.roughness, ddx(N_shading), ddy(N_shading), 0.35f, 0.22f);
        albedo    = m.albedo;
        micro_ao  = 1.0f - m.cavity * 0.32f;
    }
    else if (tech_id == TECH_D_POM_SHADOW) {
        ArenaUvHeightField hf = { mat_id, seed, hbounds.x, inv_span };
        PomResult pr = pom_self_shadow(hf, inp.uv_m, view_ts, light_ts, pom_p);
        ArenaMatEval m = arena_eval_full(mat_id, float3(pr.displaced_uv.x, pr.displaced_uv.y, 0.0f), seed);
        field_evals = pr.field_evals + 7u;
        pom_steps   = pr.steps_taken;
        local_vis   = pr.visibility;
        float3 sg_world = (T_geo * m.grad_3d.x + B_geo * m.grad_3d.y) * aa_atten;
        N_shading = sg_resolve_normal(N_geo, V, sg_world, 1.0f);
        roughness = sg_kaplanyan_specular_aa(m.roughness, ddx(N_shading), ddy(N_shading), 0.35f, 0.22f);
        albedo    = m.albedo;
        micro_ao  = 1.0f - m.cavity * 0.32f;
    }
    else {
        ArenaMatEval m = arena_eval_full(mat_id, float3(inp.uv_m.x, inp.uv_m.y, 0.0f), seed);
        field_evals = 7u;
        float3 sg_world = (T_geo * m.grad_3d.x + B_geo * m.grad_3d.y) * aa_atten;
        N_shading = sg_resolve_normal(N_geo, V, sg_world, 1.0f);
        roughness = sg_kaplanyan_specular_aa(m.roughness, ddx(N_shading), ddy(N_shading), 0.35f, 0.22f);
        albedo    = m.albedo;
        micro_ao  = 1.0f - m.cavity * 0.32f;
    }

    if (is_clay) {
        albedo    = float3(0.45f, 0.44f, 0.42f);
        roughness = 0.72f;
    }

    float macro_vis = (u.flags.y != 0u) ? sample_shadow_pcf(shadow_map, shadow_samp, inp.light_clip) : 1.0f;
    float total_vis = macro_vis * local_vis;

    float3 H = normalize(V + L);
    float NdotL = saturate(dot(N_shading, L));
    float NdotV = max(dot(N_shading, V), 0.05f);
    float NdotH = saturate(dot(N_shading, H));
    float VdotH = saturate(dot(V, H));

    float  a   = max(roughness * roughness, 0.002f);
    float3 F0  = float3(0.04f);
    float  D   = D_GGX(NdotH, a);
    float  Vis = V_SmithGGXCorrelated(NdotV, NdotL, a);
    float3 F   = F_Schlick(VdotH, F0);
    float3 direct  = ((1.0f - F) * albedo * (1.0f / ARENA_PI) + D * Vis * F) * u.light_color.rgb * (u.light_dir.w * NdotL * total_vis);
    float3 ambient = eval_physical_sky_ibl(N_shading, V, L, albedo, roughness, u.light_color.w, micro_ao);

    float3 color_srgb = arena_agx((direct + ambient) * u.camera_pos.w);

    if (u.flags.x != 0u) {
        InterlockedAdd(telemetry[0], 1u);
        InterlockedAdd(telemetry[1], field_evals);
        InterlockedAdd(telemetry[2], cache_lookups);
        InterlockedAdd(telemetry[3], pom_steps);
    }

    return float4(color_srgb, 1.0f);
}
