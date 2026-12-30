// Bob / Aethera Procedural Surface Research — F_v3 Sub-1ms GPU LOD Ladder
// Compact 2-Texture Packed Cache (8 B/texel vs 18 B/texel F_v2 = 2.25x less BW):
//   Tex0 (RGBA8_Unorm): Albedo.rgb (sRGB-encoded) + Height.a (quantized [0,1])
//   Tex1 (RGBA8_Unorm): GradX (snorm8) + GradY (snorm8) + Roughness + BakedHorizonAO
// 5-Distance Continuous LOD Ladder (FP16 `half` ALU, zero popping, zero tiling, zero shimmering):
//   Tier 0 (0-8m)   : 2 packed fetches + 1-tap parallax + 2-tap micro-shadow + disp morph + SG
//   Tier 1 (8-25m)  : 2 packed fetches + 0 shadow taps + disp=0 + Toksvig AA
//   Tier 2 (25-80m) : mip 4-5 + Dual-Scale Macro Anti-Tiling (0 3D noise cost)
//   Tier 3 (80-300m): 1 fetch mip 6-8 + macro albedo/normal
//   Tier 4 (>300m)  : 0 texture fetches + Physical Rayleigh/Mie Aerial Perspective
// License: 100% MIT clean-room. Zero external textures.

module surface_lod;

public static const float LOD_PI         = 3.14159265358979323846f;
public static const float LOD_INV_PI     = 0.31830988618379067154f;
public static const float LOD_GRAD_SCALE = 2.60f;
public static const float LOD_INV_GRAD   = 1.0f / 2.60f;

public struct LodWeights {
    public float w_disp, w_micro_shadow, w_detail, w_macro_anti_tile, w_horizon;
    public uint  tier_id;
};

public struct LodTex0H { public half3 albedo_lin; public half height01; };
public struct LodTex1H { public half2 grad_xy; public half roughness; public half horizon_ao; };

public struct LodSurfaceSampleH {
    public half3 albedo_lin;
    public half2 grad_xy;
    public half  roughness, horizon_ao, height01, micro_vis;
    public uint  tex_fetches;
};

public struct LodShadeParams {
    public float3 light_dir;       public float sun_intensity;
    public float3 light_color;     public float ambient_intensity;
    public float3 macro_albedo;    public float macro_roughness;
    public float  h_span_m, tile_m, exposure, aerial_density;
};

public struct LodTestInput {
    public float4 albedo_h;  // xyz = linear albedo, w = height_m
    public float4 grad_r_ao; // xy = grad_xy, z = roughness, w = horizon_ao
    public float4 pos_dist;  // xyz = world pos, w = camera distance (m)
    public float4 view_fp;   // xyz = view dir, w = footprint (m)
};

public struct LodTestOutput {
    public float4 color_tier;      // rgb = AgX sRGB, w = float(tier_id)
    public float4 unpacked_alb_h;  // rgb = unpacked linear albedo, w = unpacked height01
    public float4 unpacked_g_r_ao; // xy = unpacked grad, z = Toksvig roughness, w = horizon_ao
    public float4 weights;         // x=w_disp, y=w_micro_shadow, z=w_macro_anti_tile, w=w_horizon
};

// --- 1. Compact 2-Texture Packing & Unpacking (RGBA8_Unorm x 2 = 8 B/texel) ---

public float3 lod_linear_to_srgb(float3 c) {
    float3 x = max(c, float3(0.0f));
    float3 hi = 1.055f * exp2(log2(max(x, float3(1e-6f))) * (1.0f / 2.4f)) - 0.055f;
    return saturate(select(x <= 0.0031308f, x * 12.92f, hi));
}

public half3 lod_srgb_to_linear_h(half3 c) {
    half3 x = saturate(c);
    return x * (x * (x * 0.305306011h + 0.682171111h) + 0.012522878h);
}

public float4 lod_pack_tex0(float3 albedo_lin, float height_m, float h_min, float inv_span) {
    return float4(lod_linear_to_srgb(albedo_lin), saturate((height_m - h_min) * inv_span));
}

public float4 lod_pack_tex1(float2 grad_xy, float roughness, float horizon_ao, float inv_grad_scale) {
    float2 g = saturate(clamp(grad_xy * inv_grad_scale, -1.0f, 1.0f) * 0.5f + 0.5f);
    return float4(g.x, g.y, saturate(roughness), saturate(horizon_ao));
}

public LodTex0H lod_unpack_tex0_h(half4 t0) {
    LodTex0H o; o.albedo_lin = lod_srgb_to_linear_h(t0.rgb); o.height01 = t0.a; return o;
}

public LodTex1H lod_unpack_tex1_h(half4 t1, half grad_scale) {
    LodTex1H o;
    o.grad_xy = (t1.rg * 2.0h - 1.0h) * grad_scale;
    o.roughness = max(t1.b, 0.04h);
    o.horizon_ao = t1.a;
    return o;
}

// --- 2. Startup GPU-Baked 8-Direction Horizon AO (replaces 8-tap runtime shadow) ---

public float lod_compute_horizon_ao(
    Texture2D<float4> tex0, SamplerState linear_samp,
    float2 uv01, float h_span_m, float tile_m, uint tex_size, float cavity_ao
) {
    float h0 = tex0.SampleLevel(linear_samp, uv01, 0.0f).a;
    float h_scale = h_span_m / max(tile_m, 1e-4f);
    float texel = 1.0f / float(max(tex_size, 1u));
    static const float2 kDirs[8] = {
        float2( 1.000000f,  0.000000f), float2( 0.707107f,  0.707107f),
        float2( 0.000000f,  1.000000f), float2(-0.707107f,  0.707107f),
        float2(-1.000000f,  0.000000f), float2(-0.707107f, -0.707107f),
        float2( 0.000000f, -1.000000f), float2( 0.707107f, -0.707107f)
    };
    static const float kRadii[4] = { 2.5f, 6.5f, 15.0f, 34.0f };
    static const float kMips[4]  = { 0.0f, 1.0f,  2.0f,  3.0f };
    float vis_sum = 0.0f;
    for (uint d = 0u; d < 8u; ++d) {
        float max_tan = 0.0f;
        for (uint r = 0u; r < 4u; ++r) {
            float duv = kRadii[r] * texel;
            float dh  = (tex0.SampleLevel(linear_samp, uv01 + kDirs[d] * duv, kMips[r]).a - h0) * h_scale;
            if (dh > 0.0f) max_tan = max(max_tan, dh / max(duv, 1e-5f));
        }
        vis_sum += 1.0f / (1.0f + max_tan * max_tan * 0.85f);
    }
    float horizon_vis = saturate(vis_sum * 0.125f);
    return saturate(lerp(0.75f, 1.0f, horizon_vis) * lerp(0.55f, 1.0f, saturate(cavity_ao)));
}

// --- 3. Continuous 5-Distance LOD Weights (Zero Popping) ---

public LodWeights lod_compute_weights(float dist_m) {
    float d = max(dist_m, 0.0f);
    LodWeights w;
    w.w_disp            = 1.0f - smoothstep(4.0f,    8.0f, d);
    w.w_micro_shadow    = 1.0f - smoothstep(5.5f,    8.0f, d);
    w.w_detail          = 1.0f - smoothstep(68.0f,  85.0f, d);
    w.w_macro_anti_tile = smoothstep(18.0f, 30.0f, d) * (1.0f - smoothstep(75.0f, 90.0f, d));
    w.w_horizon         = smoothstep(220.0f, 300.0f, d);
    w.tier_id = (d < 8.0f) ? 0u : ((d < 25.0f) ? 1u : ((d < 80.0f) ? 2u : ((d < 300.0f) ? 3u : 4u)));
    return w;
}

// --- 4. Unified 5-Tier Packed Sampler (2-Tap Shadow Tier 0, Anti-Tiling Tier 2) ---

public half lod_micro_shadow_2tap(
    Texture2D<float4> tex0, SamplerState aniso_samp,
    float2 uv01, half cur_h01, float2 duv_dx, float2 duv_dy,
    float3 light_ts, float h_span_m, float tile_m, half baked_ao, half w_micro
) {
    if (light_ts.z <= 0.03f) return 0.0h;
    half rem_h = 1.0h - cur_h01 - 0.02h;
    if (rem_h <= 0.01h) return 1.0h;
    float2 lratio = light_ts.xy / max(light_ts.z, 0.16f);
    float  llen2  = dot(lratio, lratio);
    lratio *= min(1.0f, 3.6f * rsqrt(max(llen2, 1e-8f)));
    float2 sspan = lratio * ((h_span_m / max(tile_m, 1e-4f)) * float(rem_h));
    half h1 = half(tex0.SampleGrad(aniso_samp, uv01 + sspan * 0.34f, duv_dx, duv_dy).a);
    half h2 = half(tex0.SampleGrad(aniso_samp, uv01 + sspan * 0.76f, duv_dx, duv_dy).a);
    half r1 = cur_h01 + 0.022h + rem_h * 0.34h;
    half r2 = cur_h01 + 0.022h + rem_h * 0.76h;
    half occ = max(max(h1 - r1, 0.0h) * 3.8h, max(h2 - r2, 0.0h) * 2.6h);
    half dyn_vis = saturate(1.0h - occ) * lerp(0.82h, 1.0h, smoothstep(0.20h, 0.78h, baked_ao));
    return lerp(lerp(0.62h, 1.0h, baked_ao), dyn_vis, w_micro);
}

public LodSurfaceSampleH lod_sample_packed_5tier(
    Texture2D<float4> tex0, Texture2D<float4> tex1,
    SamplerState aniso_samp, SamplerState linear_samp,
    float2 uv01, float2 duv_dx, float2 duv_dy,
    float3 view_ts, float3 light_ts, float dist_m, LodShadeParams sp
) {
    LodWeights w = lod_compute_weights(dist_m);
    LodSurfaceSampleH o;
    o.tex_fetches = 0u;

    // Tier 4 (>=300m): 0 texture fetches! Analytical macro + Aerial Perspective
    if (w.w_horizon >= 0.995f) {
        o.albedo_lin = half3(sp.macro_albedo); o.grad_xy = half2(0.0h, 0.0h);
        o.roughness = half(sp.macro_roughness); o.horizon_ao = 0.85h;
        o.height01 = 0.5h; o.micro_vis = 1.0h;
        return o;
    }

    // Tier 3 (85-300m): 1 texture fetch (mip 6.5-8.5) + macro albedo/normal, 0 shimmering
    if (w.w_detail <= 0.001f) {
        float mip_far = clamp(6.5f + (dist_m - 85.0f) * 0.015f, 6.5f, 8.5f);
        float2 uv_rot = float2(uv01.x * 0.7986355f - uv01.y * 0.6018150f,
                               uv01.x * 0.6018150f + uv01.y * 0.7986355f) * 0.137f + float2(0.31f, 0.67f);
        LodTex0H u0 = lod_unpack_tex0_h(half4(tex0.SampleLevel(linear_samp, uv_rot, mip_far)));
        o.tex_fetches = 1u;
        o.albedo_lin = lerp(lerp(u0.albedo_lin, half3(sp.macro_albedo), 0.35h), half3(sp.macro_albedo), half(w.w_horizon));
        o.grad_xy = half2(0.0h, 0.0h); o.roughness = half(sp.macro_roughness);
        o.horizon_ao = 0.84h; o.height01 = u0.height01; o.micro_vis = 1.0h;
        return o;
    }

    // Tier 2 (30-68m): mip 4-5 + Dual-Scale Macro Anti-Tiling (0 3D noise)
    if (dist_m >= 30.0f && dist_m <= 68.0f) {
        float mip_t2 = clamp(4.0f + (dist_m - 30.0f) * 0.038f, 4.0f, 5.5f);
        float2 uv_r1 = float2(uv01.x * 0.7986355f - uv01.y * 0.6018150f,
                              uv01.x * 0.6018150f + uv01.y * 0.7986355f) * 0.3713f + float2(0.37f, 0.71f);
        float2 uv_r2 = float2(uv01.x * 0.3255682f + uv01.y * 0.9455186f,
                             -uv01.x * 0.9455186f + uv01.y * 0.3255682f) * 0.1437f + float2(0.19f, 0.53f);
        half4 m1 = half4(tex0.SampleLevel(linear_samp, uv_r1, mip_t2));
        half4 m2 = half4(tex0.SampleLevel(linear_samp, uv_r2, mip_t2 + 1.2f));
        o.tex_fetches = 2u;
        half2 wp = frac(half2(uv01) * half2(0.04615h, 0.03661h));
        half2 tri = abs(wp * 2.0h - 1.0h);
        half wave = saturate(tri.x * 0.65h + tri.y * 0.35h);
        o.albedo_lin = lerp(lod_srgb_to_linear_h(m1.rgb), lod_srgb_to_linear_h(m2.rgb), lerp(0.35h, 0.65h, wave));
        o.height01 = lerp(m1.a, m2.a, 0.5h); o.grad_xy = half2(0.0h, 0.0h);
        o.roughness = half(sp.macro_roughness); o.horizon_ao = 0.84h; o.micro_vis = 0.92h;
        return o;
    }

    // Tier 2 -> Tier 3 smooth handoff (68-85m)
    if (dist_m > 68.0f) {
        half t3 = half(1.0f - w.w_detail);
        float2 uv_r1  = float2(uv01.x * 0.7986355f - uv01.y * 0.6018150f,
                               uv01.x * 0.6018150f + uv01.y * 0.7986355f) * 0.3713f + float2(0.37f, 0.71f);
        float2 uv_rot = float2(uv01.x * 0.7986355f - uv01.y * 0.6018150f,
                               uv01.x * 0.6018150f + uv01.y * 0.7986355f) * 0.137f + float2(0.31f, 0.67f);
        half4 m1 = half4(tex0.SampleLevel(linear_samp, uv_r1, 5.5f));
        half4 m3 = half4(tex0.SampleLevel(linear_samp, uv_rot, 6.5f));
        o.tex_fetches = 2u;
        half3 a_t3 = lerp(lod_srgb_to_linear_h(m3.rgb), half3(sp.macro_albedo), 0.35h);
        o.albedo_lin = lerp(lod_srgb_to_linear_h(m1.rgb), a_t3, t3);
        o.height01 = lerp(m1.a, m3.a, t3); o.grad_xy = half2(0.0h, 0.0h);
        o.roughness = half(sp.macro_roughness); o.horizon_ao = 0.84h; o.micro_vis = lerp(0.92h, 1.0h, t3);
        return o;
    }

    // Tier 0 / Tier 1 (0-30m): 2 packed aniso fetches + 1-tap parallax in Tier 0
    float2 sample_uv = uv01;
    half4 raw0 = half4(tex0.SampleGrad(aniso_samp, sample_uv, duv_dx, duv_dy));
    o.tex_fetches = 1u;
    if (w.w_micro_shadow > 0.001f) {
        float vz = max(view_ts.z, 0.30f);
        sample_uv = uv01 + (view_ts.xy / vz) * ((float(raw0.a) - 0.5f) * (sp.h_span_m * 0.45f / max(sp.tile_m, 1e-4f)) * w.w_micro_shadow);
        raw0 = half4(tex0.SampleGrad(aniso_samp, sample_uv, duv_dx, duv_dy));
        o.tex_fetches += 1u;
    }
    half4 raw1 = half4(tex1.SampleGrad(aniso_samp, sample_uv, duv_dx, duv_dy));
    o.tex_fetches += 1u;

    LodTex0H u0 = lod_unpack_tex0_h(raw0);
    LodTex1H u1 = lod_unpack_tex1_h(raw1, half(LOD_GRAD_SCALE));
    o.albedo_lin = u0.albedo_lin; o.height01 = u0.height01;
    o.grad_xy = u1.grad_xy; o.roughness = u1.roughness; o.horizon_ao = u1.horizon_ao;

    // Smooth Tier 1 -> Tier 2 handoff across 18-30m
    if (w.w_macro_anti_tile > 0.001f) {
        float2 uv_r1 = float2(uv01.x * 0.7986355f - uv01.y * 0.6018150f,
                              uv01.x * 0.6018150f + uv01.y * 0.7986355f) * 0.3713f + float2(0.37f, 0.71f);
        half3 a1 = lod_srgb_to_linear_h(half4(tex0.SampleLevel(linear_samp, uv_r1, 4.0f)).rgb);
        o.tex_fetches += 1u;
        half bk = half(w.w_macro_anti_tile);
        o.albedo_lin = lerp(o.albedo_lin, a1, bk);
        o.grad_xy *= (1.0h - bk);
        o.roughness = lerp(o.roughness, half(sp.macro_roughness), bk);
        o.horizon_ao = lerp(o.horizon_ao, 0.84h, bk);
    }

    if (w.w_micro_shadow > 0.001f) {
        o.micro_vis = lod_micro_shadow_2tap(
            tex0, aniso_samp, sample_uv, o.height01, duv_dx, duv_dy,
            light_ts, sp.h_span_m, sp.tile_m, o.horizon_ao, half(w.w_micro_shadow)
        );
        o.tex_fetches += 2u;
    } else {
        o.micro_vis = lerp(lerp(0.55h, 1.0h, o.horizon_ao), 0.92h, half(w.w_macro_anti_tile));
    }
    return o;
}

// --- 5. FP16 (`half`) Mikkelsen SG, Toksvig AA, EON/GGX PBR, Sky, Aerial, AgX ---

public half3 lod_sg_resolve_h(half3 N_geo, half3 V, half3 sg_world, half strength) {
    half3 N = N_geo * rsqrt(max(dot(N_geo, N_geo), 1e-4h));
    half3 raw = N - (sg_world - dot(sg_world, N) * N) * strength;
    half3 cand = raw * rsqrt(max(dot(raw, raw), 1e-4h));
    half ndv = dot(cand, V);
    half blend = saturate((0.05h - ndv) * 4.0h);
    half3 fixed_n = lerp(cand, N, blend);
    return fixed_n * rsqrt(max(dot(fixed_n, fixed_n), 1e-4h));
}

public half lod_toksvig_aa_h(half roughness, half2 grad_xy, half fp_m, half dist_m) {
    half var_n = dot(grad_xy, grad_xy) * 0.075h * (saturate(fp_m * 22.0h) + saturate(dist_m * 0.014h) * 0.85h);
    return clamp(sqrt(max(saturate(roughness * roughness + var_n), 1e-4h)), 0.04h, 0.98h);
}

public half lod_kaplanyan_aa_h(half roughness, half3 dNdx, half3 dNdy) {
    half var_n = min(0.35h * (dot(dNdx, dNdx) + dot(dNdy, dNdy)), 0.22h);
    return clamp(sqrt(max(saturate(roughness * roughness + var_n), 1e-4h)), 0.04h, 0.98h);
}

public half3 lod_eon_diffuse_h(half3 albedo, half roughness, half NdotL, half NdotV, half LdotV) {
    half r = saturate(roughness);
    half s = LdotV - NdotL * NdotV;
    half t = (s > 0.0h) ? max(max(NdotL, NdotV), 0.20h) : 1.0h;
    half inv_pi = half(LOD_INV_PI);
    half A = 1.0h / (1.0h + (0.5h - 0.6666667h * inv_pi) * r);
    half f_ss = A + (r * A) * (s / t);
    half3 alb = saturate(albedo);
    half3 f_ms = alb * (0.153h * r) * saturate(0.25h + 0.75h * NdotV);
    return (alb * max(f_ss, 0.0h) + f_ms) * inv_pi;
}

public half3 lod_ggx_specular_h(half NdotH, half NdotV, half NdotL, half VdotH, half roughness, half3 F0) {
    half a  = max(roughness * roughness, 0.004h);
    half a2 = a * a;
    half dd = (NdotH * NdotH) * (a2 - 1.0h) + 1.0h;
    half D  = a2 / max(half(LOD_PI) * dd * dd, 1e-4h);
    half v_term = NdotL * sqrt(max(NdotV * NdotV * (1.0h - a2) + a2, 1e-4h))
                + NdotV * sqrt(max(NdotL * NdotL * (1.0h - a2) + a2, 1e-4h));
    half Vis = 0.5h / max(v_term, 1e-4h);
    half omv = saturate(1.0h - VdotH); half omv2 = omv * omv;
    return (F0 + (1.0h - F0) * (omv2 * omv2 * omv)) * (D * Vis);
}

public half3 lod_sky_eval_h(half3 d, half3 sun_dir) {
    half y = d.y;
    half cg = clamp(dot(d, sun_dir), -1.0h, 1.0h);
    half day = smoothstep(-0.12h, 0.0h, sun_dir.y);
    half3 rayleigh = lerp(half3(0.58h, 0.72h, 0.90h), half3(0.18h, 0.38h, 0.78h), sqrt(max(saturate(y), 0.0h)));
    half hg = max(1.5776h - 1.52h * cg, 0.02h);
    half inv_shg = rsqrt(hg);
    half mie = 0.018h * inv_shg * inv_shg * inv_shg;
    half3 sky_col = (rayleigh * 0.95h + half3(1.00h, 0.88h, 0.72h) * min(mie, 1.6h)) * day;
    return (y < 0.0h) ? lerp(sky_col, half3(0.28h, 0.23h, 0.18h) * day, sqrt(max(saturate(-y), 0.0h))) : sky_col;
}

public half3 lod_aerial_perspective_h(half3 radiance, float dist_m, half3 view_ray, half3 sun_dir, half aerial_density) {
    float d_eff = max(dist_m - 18.0f, 0.0f);
    if (d_eff <= 0.1f) return radiance;
    half3 tr = exp2(-half(d_eff) * half3(0.9810h, 1.3273h, 1.9044h) * aerial_density);
    half3 rd_raw = half3(view_ray.x, max(view_ray.y, 0.02h), view_ray.z);
    half3 rd_h = rd_raw * rsqrt(max(dot(rd_raw, rd_raw), 1e-4h));
    half3 inscat = lod_sky_eval_h(rd_h, sun_dir) * 0.88h;
    tr *= (1.0h - half(smoothstep(240.0f, 420.0f, dist_m)) * 0.88h);
    return radiance * tr + inscat * (1.0h - tr);
}

public half3 lod_agx_h(half3 c) {
    half3 x = half3(dot(c, half3(0.8425h, 0.0784h, 0.0792h)),
                    dot(c, half3(0.0423h, 0.8785h, 0.0792h)),
                    dot(c, half3(0.0424h, 0.0784h, 0.8791h)));
    half3 v = saturate(half3((log2(max(float3(x), float3(1e-7f))) + 12.47393f) * (1.0f / 16.5f)));
    half3 v2 = v * v; half3 v4 = v2 * v2;
    half3 q = 15.5h * v4 * v2 - 40.14h * v4 * v + 31.96h * v4 - 6.868h * v2 * v + 0.4298h * v2 + 0.1191h * v - 0.00232h;
    half3 o = saturate(half3(dot(q, half3( 1.1969h, -0.0980h, -0.0990h)),
                             dot(q, half3(-0.0529h,  1.1519h, -0.0990h)),
                             dot(q, half3(-0.0530h, -0.0980h,  1.1511h))));
    o = exp2(log2(max(o, half3(1e-4h))) * 1.16h);
    half luma = dot(o, half3(0.2126h, 0.7152h, 0.0722h));
    return saturate(half3(luma) + (o - half3(luma)) * 1.12h);
}

public half3 lod_shade_pixel_h(
    LodSurfaceSampleH surf, half3 N_geo, half3 T_geo, half3 B_geo, half3 V,
    half fp_m, float dist_m, half macro_vis, LodShadeParams sp
) {
    half3 Lraw = half3(sp.light_dir);
    half3 L = Lraw * rsqrt(max(dot(Lraw, Lraw), 1e-4h));
    if (dist_m >= 30.0f) {
        half  NdotL = saturate(dot(N_geo, L));
        half3 env_d = lerp(half3(0.32h, 0.25h, 0.18h), half3(0.30h, 0.48h, 0.78h), saturate(N_geo.y * 0.5h + 0.5h));
        half3 direct_far  = surf.albedo_lin * half(LOD_INV_PI * 1.04f) * half3(sp.light_color)
                          * (half(sp.sun_intensity) * NdotL * macro_vis * surf.micro_vis);
        half3 ambient_far = (surf.albedo_lin * env_d * 0.96h + half3(0.012h, 0.018h, 0.028h))
                          * (surf.horizon_ao * half(sp.ambient_intensity));
        half3 rad_far = lod_aerial_perspective_h(direct_far + ambient_far, dist_m, -V, L, half(sp.aerial_density));
        return lod_agx_h(rad_far * half(sp.exposure));
    }

    half3 N = lod_sg_resolve_h(N_geo, V, T_geo * surf.grad_xy.x + B_geo * surf.grad_xy.y, 1.0h);
    half  rough = lod_toksvig_aa_h(surf.roughness, surf.grad_xy, fp_m, half(dist_m));
    half3 Hraw = V + L;
    half3 H = Hraw * rsqrt(max(dot(Hraw, Hraw), 1e-4h));
    half  NdotL = saturate(dot(N, L)), NdotV = max(dot(N, V), 0.05h);
    half  NdotH = saturate(dot(N, H)), VdotH = saturate(dot(V, H));
    half3 F0 = half3(0.04h);
    half  omvh = saturate(1.0h - VdotH); half omvh2 = omvh * omvh;
    half3 F_dir = F0 + (1.0h - F0) * (omvh2 * omvh2 * omvh);
    half3 kD_dir = 1.0h - F_dir;
    half3 direct = (kD_dir * lod_eon_diffuse_h(surf.albedo_lin, rough, NdotL, NdotV, dot(L, V))
                  + lod_ggx_specular_h(NdotH, NdotV, NdotL, VdotH, rough, F0))
                  * half3(sp.light_color) * (half(sp.sun_intensity) * NdotL * macro_vis * surf.micro_vis);

    half3 env_d = lerp(half3(0.32h, 0.25h, 0.18h), half3(0.30h, 0.48h, 0.78h), saturate(N.y * 0.5h + 0.5h));
    half3 env_s = lod_sky_eval_h(reflect(-V, N), L) * (1.0h - rough * 0.72h);
    half  omv = saturate(1.0h - NdotV); half omv2 = omv * omv;
    half3 F_ibl = F0 + (max(half3(1.0h - rough), F0) - F0) * (omv2 * omv2 * omv);
    half3 ambient = ((1.0h - F_ibl) * surf.albedo_lin * env_d + F_ibl * env_s)
                  * (surf.horizon_ao * half(sp.ambient_intensity));

    half3 rad = direct + ambient;
    if (dist_m > 18.1f) rad = lod_aerial_perspective_h(rad, dist_m, -V, L, half(sp.aerial_density));
    return lod_agx_h(rad * half(sp.exposure));
}

// --- 6. Cross-Target Compute Entry Point (Metal / SPIR-V / HLSL SM 6.0 / CPU) ---

[shader("compute")]
[numthreads(1, 1, 1)]
public void evalLodLadderBatch(
    uint3 tid : SV_DispatchThreadID,
    uniform LodShadeParams sp,
    StructuredBuffer<LodTestInput> inItems,
    RWStructuredBuffer<LodTestOutput> outItems
) {
    uint i = tid.x;
    LodTestInput inp = inItems[i];
    float dist_m = inp.pos_dist.w;
    LodWeights w = lod_compute_weights(dist_m);

    float4 p0 = round(lod_pack_tex0(inp.albedo_h.rgb, inp.albedo_h.w, -0.012f, 1.0f / max(sp.h_span_m, 1e-4f)) * 255.0f) / 255.0f;
    float4 p1 = round(lod_pack_tex1(inp.grad_r_ao.xy, inp.grad_r_ao.z, inp.grad_r_ao.w, LOD_INV_GRAD) * 255.0f) / 255.0f;
    LodTex0H u0 = lod_unpack_tex0_h(half4(p0));
    LodTex1H u1 = lod_unpack_tex1_h(half4(p1), half(LOD_GRAD_SCALE));

    float w_sg = w.w_detail * (1.0f - smoothstep(18.0f, 30.0f, dist_m));
    LodSurfaceSampleH surf;
    surf.albedo_lin  = lerp(u0.albedo_lin, half3(sp.macro_albedo), half(w.w_horizon));
    surf.grad_xy     = u1.grad_xy * half(w_sg);
    surf.roughness   = lerp(half(sp.macro_roughness), u1.roughness, half(w.w_detail));
    surf.horizon_ao  = lerp(0.85h, u1.horizon_ao, half(w.w_detail));
    surf.height01    = u0.height01;
    surf.micro_vis   = lerp(0.55h, 1.0h, surf.horizon_ao);
    surf.tex_fetches = (w.tier_id == 4u) ? 0u : ((w.tier_id == 3u) ? 1u : ((w.tier_id == 0u) ? 5u : 2u));

    half3 Vraw = half3(inp.view_fp.xyz);
    half3 V = Vraw * rsqrt(max(dot(Vraw, Vraw), 1e-4h));
    half  fp_m = half(inp.view_fp.w);
    half  tok_r = lod_toksvig_aa_h(surf.roughness, surf.grad_xy, fp_m, half(dist_m));
    half3 col   = lod_shade_pixel_h(surf, half3(0.0h, 1.0h, 0.0h), half3(1.0h, 0.0h, 0.0h), half3(0.0h, 0.0h, 1.0h), V, fp_m, dist_m, 1.0h, sp);

    LodTestOutput o;
    o.color_tier      = float4(float3(col), float(w.tier_id));
    o.unpacked_alb_h  = float4(float3(u0.albedo_lin), float(u0.height01));
    o.unpacked_g_r_ao = float4(float2(u1.grad_xy), float(tok_r), float(u1.horizon_ao));
    o.weights         = float4(w.w_disp, w.w_micro_shadow, w.w_macro_anti_tile, w.w_horizon);
    outItems[i] = o;
}
