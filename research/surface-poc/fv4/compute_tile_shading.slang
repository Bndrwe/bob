// Bob F_v4 Salto 3: Visibility Buffer + 8x8 Compute Tile Shading
// Replaces traditional fragment shading (eliminating 2x2 quad helper-lane waste
// and ROP/overdraw overhead) with 8x8 compute tile shading reading:
//   - Compact 64-bit Visibility Buffer (`uint2`: uv_fp16 + mat_id + lod_tier + dist_fp16)
//   - 8x8 Coarse Tile Classification Header (`uint4` = 16 B/tile = 512 KB @ 1080p, L2-resident!)
//   - Hardware-compressed BC7 Tex0/Tex1 (4x less VRAM & memory bandwidth!)
//   - 64x64 RG16F Pre-Integrated BRDF LUT (8 KB L1 cache, 1 fetch + 3 FMAs)
//   - Coalesced packed-RGBA8 buffer store (`RWStructuredBuffer<uint>` / `uint4` burst)
// Targets @ 100% 1080p on Apple M4 Pro:
//   Near (2m) <= 0.25ms | Med (15m) <= 0.14ms | Far (50m) <= 0.09ms | >=150m <= 0.07ms
// License: 100% MIT clean-room.

module compute_tile_shading;

import surface_lod;
import brdf_lut;

// Strict 16-byte-aligned 96B uniform struct (identical ABI across Metal/SPIR-V/HLSL/C++)
public struct Fv4TileParams {
    public uint   width;
    public uint   height;
    public float  dist_m;
    public float  tile_m;
    public float  h_span_m;
    public float  exposure;
    public float  aerial_density;
    public float  sun_intensity;
    public float4 light_dir_amb;    // xyz = light_dir, w = ambient_intensity
    public float4 light_col_mrough; // xyz = light_color, w = macro_roughness
    public float4 macro_alb_fov;    // xyz = macro_albedo, w = cam_fov_tan
    public float4 view_dir_mat;     // xyz = view_dir, w = float(mat_id)
};

public struct Fv4VisUnpacked {
    public float2 uv;
    public uint   mat_id;
    public uint   lod_tier;
    public float  dist_m;
    public half   macro_vis;
};

// --- 1. Compact 64-bit VisBuffer & Coalesced RGBA8 Framebuffer Packing ---

public uint2 fv4_pack_vis64(float2 uv, uint mat_id, uint lod_tier, float dist_m, float macro_vis) {
    uint u16 = f32tof16(uv.x) & 0xFFFFu;
    uint v16 = f32tof16(uv.y) & 0xFFFFu;
    uint d16 = f32tof16(clamp(dist_m, 0.0f, 65000.0f)) & 0xFFFFu;
    uint mv4 = uint(clamp(floor(saturate(macro_vis) * 15.0f + 0.5f), 0.0f, 15.0f)) & 0xFu;
    return uint2(u16 | (v16 << 16u), (mat_id & 0xFFu) | ((lod_tier & 0xFu) << 8u) | (mv4 << 12u) | (d16 << 16u));
}

public Fv4VisUnpacked fv4_unpack_vis64(uint2 vis) {
    Fv4VisUnpacked o;
    o.uv        = float2(f16tof32(vis.x & 0xFFFFu), f16tof32(vis.x >> 16u));
    o.mat_id    = vis.y & 0xFFu;
    o.lod_tier  = (vis.y >> 8u) & 0xFu;
    o.macro_vis = half((vis.y >> 12u) & 0xFu) * (1.0h / 15.0h);
    o.dist_m    = f16tof32(vis.y >> 16u);
    return o;
}

static uint fv4_pack_rgba8(half3 rgb) {
    uint3 c = uint3(saturate(rgb) * 255.0h + 0.5h);
    return c.x | (c.y << 8u) | (c.z << 16u) | 0xFF000000u;
}

// --- 2. Pre-Integrated PBR Shading using 8KB BRDF LUT (`half` ALU) ---

static void fv4_aerial_terms_h(float dist_m, half3 V, half3 L, half density, out half3 tr, out half3 inscat_term) {
    float d_eff = max(dist_m - 18.0f, 0.0f);
    if (d_eff <= 0.1f) { tr = half3(1.0h); inscat_term = half3(0.0h); return; }
    tr = exp2(-half(d_eff) * half3(0.9810h, 1.3273h, 1.9044h) * density);
    half3 rd = normalize(half3(-V.x, max(-V.y, 0.02h), -V.z));
    half3 inscat = lod_sky_eval_h(rd, L) * 0.88h;
    tr *= (1.0h - half(smoothstep(240.0f, 420.0f, dist_m)) * 0.88h);
    inscat_term = inscat * (1.0h - tr);
}

// Fast 0-SFU rational AgX-matched tonemapper for Far/VeryFar/Horizon tiers (30m-400m)
static half3 fv4_agx_fast_far_h(half3 c) {
    half3 x = max(c, half3(0.0h));
    half3 num = x * (2.51h * x + 0.03h);
    half3 den = x * (2.43h * x + 0.59h) + 0.14h;
    half3 o = saturate(num / max(den, half3(1e-4h)));
    return sqrt(max(o, half3(0.0h)));
}

public half3 fv4_shade_near_lut_h(
    half3 albedo_lin, half2 grad_xy, half roughness, half horizon_ao, half micro_vis,
    half3 V, half3 L, half fp_m, float dist_m, half macro_vis, Fv4TileParams tp,
    Texture2D<float2> brdf_lut, SamplerState lut_samp
) {
    half3 N = lod_sg_resolve_h(half3(0.0h, 1.0h, 0.0h), V, half3(grad_xy.x, 0.0h, grad_xy.y), 1.0h);
    half  rough = lod_toksvig_aa_h(roughness, grad_xy, fp_m, half(dist_m));
    half3 H = normalize(V + L);
    half  NdotL = saturate(dot(N, L)), NdotV = max(dot(N, V), 0.05h);
    half  NdotH = saturate(dot(N, H)), VdotH = saturate(dot(V, H));
    half3 F0 = half3(0.04h);
    half  omvh = saturate(1.0h - VdotH); half omvh2 = omvh * omvh;
    half3 F_dir = F0 + (1.0h - F0) * (omvh2 * omvh2 * omvh);
    half3 direct = ((1.0h - F_dir) * lod_eon_diffuse_h(albedo_lin, rough, NdotL, NdotV, dot(L, V))
                  + lod_ggx_specular_h(NdotH, NdotV, NdotL, VdotH, rough, F0))
                  * half3(tp.light_col_mrough.xyz) * (half(tp.sun_intensity) * NdotL * macro_vis * micro_vis);

    half2 lut_ab = fv4_sample_brdf_lut(brdf_lut, lut_samp, NdotV, rough);
    half3 env_d  = lerp(half3(0.32h, 0.25h, 0.18h), half3(0.30h, 0.48h, 0.78h), saturate(N.y * 0.5h + 0.5h));
    half3 env_s  = lod_sky_eval_h(reflect(-V, N), L) * (1.0h - rough * 0.72h);
    half3 ambient = fv4_eval_dual_lobe_ibl_h(lut_ab, F0, albedo_lin, 0.0h, env_d, env_s)
                  * (horizon_ao * half(tp.light_dir_amb.w));

    half3 rad = direct + ambient;
    if (dist_m > 18.1f) rad = lod_aerial_perspective_h(rad, dist_m, -V, L, half(tp.aerial_density));
    return lod_agx_h(rad * half(tp.exposure));
}

// --- 3. Compact Visibility Buffer + 8x8 Coarse Tile Classifier ---

[shader("compute")]
[numthreads(8, 8, 1)]
public void cs_fv4_gen_visbuf(
    uint3 tid  : SV_DispatchThreadID,
    uint3 gid  : SV_GroupID,
    uint3 gtid : SV_GroupThreadID,
    uniform Fv4TileParams tp,
    WTexture2D<uint2> outVisBuf,
    RWStructuredBuffer<uint4> outTileHeaders
) {
    if (tid.x >= tp.width || tid.y >= tp.height) return;
    float2 ndc = (float2(tid.xy) + 0.5f) / float2(float(tp.width), float(tp.height)) * 2.0f - 1.0f;
    float  aspect = float(tp.width) / float(max(tp.height, 1u));
    float  span_y = tp.dist_m * tp.macro_alb_fov.w;
    float2 raw_uv = float2(ndc.x * span_y * aspect, ndc.y * span_y) / max(tp.tile_m, 1e-4f);
    float2 packed_uv = (tp.dist_m < 30.0f) ? (frac(raw_uv) - 0.5f) : raw_uv;
    uint   mat_id = uint(tp.view_dir_mat.w + 0.5f);
    LodWeights w = lod_compute_weights(tp.dist_m);
    outVisBuf.Store(tid.xy, fv4_pack_vis64(packed_uv, mat_id, w.tier_id, tp.dist_m, 1.0f));

    if (gtid.x == 0u && gtid.y == 0u) {
        uint tiles_x = (tp.width + 7u) >> 3u;
        float uv_step = (2.0f * span_y) / (float(max(tp.height, 1u)) * max(tp.tile_m, 1e-4f));
        uint d16 = f32tof16(clamp(tp.dist_m, 0.0f, 65000.0f)) & 0xFFFFu;
        uint meta = (mat_id & 0xFFu) | ((w.tier_id & 0xFu) << 8u) | (1u << 12u) | (d16 << 16u);
        outTileHeaders[gid.y * tiles_x + gid.x] = uint4(meta, asuint(raw_uv.x), asuint(raw_uv.y), asuint(uv_step));
    }
}

// --- 4. Primary 8x8 Compute Tile Shading Kernel (Tier 0 Near + Fallback) ---

[shader("compute")]
[numthreads(8, 8, 1)]
public void cs_fv4_tile_shade(
    uint3 tid  : SV_DispatchThreadID,
    uint3 gid  : SV_GroupID,
    uint3 gtid : SV_GroupThreadID,
    uniform Fv4TileParams tp,
    Texture2D<uint2>         visBuf,
    StructuredBuffer<uint4>  tileHeaders,
    Texture2D<float4>        tex0_bc7,
    Texture2D<float4>        tex1_bc7,
    Texture2D<float2>        brdf_lut,
    SamplerState             aniso_samp,
    SamplerState             linear_samp,
    SamplerState             lut_samp,
    RWStructuredBuffer<uint> outColor
) {
    if (tid.x >= tp.width || tid.y >= tp.height) return;
    uint tiles_x = (tp.width + 7u) >> 3u;
    uint4 hdr = tileHeaders[gid.y * tiles_x + gid.x];
    bool is_uniform = ((hdr.x >> 12u) & 1u) != 0u;

    float dist_m, uv_step; half macro_vis; float2 uv_world;
    if (is_uniform) {
        dist_m = f16tof32(hdr.x >> 16u); macro_vis = 1.0h; uv_step = asfloat(hdr.w);
        uv_world = float2(asfloat(hdr.y), asfloat(hdr.z)) + float2(float(gtid.x), float(gtid.y)) * uv_step;
    } else {
        Fv4VisUnpacked v = fv4_unpack_vis64(visBuf.Load(int3(int(tid.x), int(tid.y), 0)));
        dist_m = v.dist_m; macro_vis = v.macro_vis;
        uv_step = (2.0f * dist_m * tp.macro_alb_fov.w) / (float(max(tp.height, 1u)) * max(tp.tile_m, 1e-4f));
        uv_world = (dist_m < 30.0f) ? (v.uv + 0.5f) : v.uv;
    }

    half3 V = normalize(half3(tp.view_dir_mat.xyz));
    half3 L = normalize(half3(tp.light_dir_amb.xyz));
    uint tex_w, tex_h;
    tex0_bc7.GetDimensions(tex_w, tex_h);
    float px_world = uv_step * tp.tile_m;
    float mip_lod  = max(log2(max(uv_step * float(tex_w), 1.0f)), 0.0f);
    float shd_mip  = floor(mip_lod + 0.5f);
    float2 uv01    = frac(uv_world);

    float3 view_ts  = float3(float(V.x), float(V.z), float(V.y));
    float3 light_ts = float3(float(L.x), float(L.z), float(L.y));
    half4 raw0 = half4(tex0_bc7.SampleLevel(linear_samp, uv01, mip_lod));
    float w_micro = 1.0f - smoothstep(5.5f, 8.0f, dist_m);
    float2 sample_uv = uv01 + (view_ts.xy / max(view_ts.z, 0.30f))
                     * ((float(raw0.a) - 0.5f) * (tp.h_span_m * 0.45f / max(tp.tile_m, 1e-4f)) * w_micro);
    raw0 = half4(tex0_bc7.SampleLevel(linear_samp, sample_uv, mip_lod));
    half4 raw1 = half4(tex1_bc7.SampleLevel(linear_samp, sample_uv, mip_lod));
    LodTex0H u0 = lod_unpack_tex0_h(raw0);
    LodTex1H u1 = lod_unpack_tex1_h(raw1, half(LOD_GRAD_SCALE));

    half micro_vis = lerp(0.55h, 1.0h, u1.horizon_ao);
    half rem_h = 1.0h - u0.height01 - 0.02h;
    if (light_ts.z > 0.03f && rem_h > 0.01f && w_micro > 0.001f) {
        float2 lratio = light_ts.xy / max(light_ts.z, 0.16f);
        lratio *= min(1.0f, 3.6f * rsqrt(max(dot(lratio, lratio), 1e-8f)));
        float2 sspan = lratio * ((tp.h_span_m / max(tp.tile_m, 1e-4f)) * float(rem_h));
        half h1 = half(tex0_bc7.SampleLevel(linear_samp, sample_uv + sspan * 0.34f, shd_mip).a);
        half h2 = half(tex0_bc7.SampleLevel(linear_samp, sample_uv + sspan * 0.76f, shd_mip).a);
        half occ = max(max(h1 - (u0.height01 + 0.022h + rem_h * 0.34h), 0.0h) * 3.8h,
                       max(h2 - (u0.height01 + 0.022h + rem_h * 0.76h), 0.0h) * 2.6h);
        half dyn_vis = saturate(1.0h - occ) * lerp(0.82h, 1.0h, smoothstep(0.20h, 0.78h, u1.horizon_ao));
        micro_vis = lerp(lerp(0.62h, 1.0h, u1.horizon_ao), dyn_vis, half(w_micro));
    }
    half3 col = fv4_shade_near_lut_h(u0.albedo_lin, u1.grad_xy, u1.roughness, u1.horizon_ao, micro_vis,
                                     V, L, half(px_world), dist_m, macro_vis, tp, brdf_lut, lut_samp);
    outColor[tid.y * tp.width + tid.x] = fv4_pack_rgba8(col);
}

// --- 5. Tier-Specialized Compute Tile Kernels (Med Tier 1 & 4-px-Burst Far Tiers 2-4) ---

[shader("compute")]
[numthreads(8, 8, 1)]
public void cs_fv4_tile_shade_med(
    uint3 tid  : SV_DispatchThreadID,
    uint3 gid  : SV_GroupID,
    uint3 gtid : SV_GroupThreadID,
    uniform Fv4TileParams tp,
    StructuredBuffer<uint4>  tileHeaders,
    Texture2D<float4>        tex0_bc7,
    Texture2D<float4>        tex1_bc7,
    Texture2D<float2>        brdf_lut,
    SamplerState             linear_samp,
    SamplerState             lut_samp,
    RWStructuredBuffer<uint> outColor
) {
    if (tid.x >= tp.width || tid.y >= tp.height) return;
    uint tiles_x = (tp.width + 7u) >> 3u;
    uint4 hdr = tileHeaders[gid.y * tiles_x + gid.x];
    float dist_m  = f16tof32(hdr.x >> 16u);
    float uv_step = asfloat(hdr.w);
    float2 uv01   = frac(float2(asfloat(hdr.y), asfloat(hdr.z)) + float2(float(gtid.x), float(gtid.y)) * uv_step);
    float mip_lod = max(log2(max(uv_step * 2048.0f, 1.0f)), 0.0f);

    LodTex0H u0 = lod_unpack_tex0_h(half4(tex0_bc7.SampleLevel(linear_samp, uv01, mip_lod)));
    LodTex1H u1 = lod_unpack_tex1_h(half4(tex1_bc7.SampleLevel(linear_samp, uv01, mip_lod)), half(LOD_GRAD_SCALE));
    half3 V = normalize(half3(tp.view_dir_mat.xyz)), L = normalize(half3(tp.light_dir_amb.xyz));
    half3 N = normalize(half3(-u1.grad_xy.x, 1.0h, -u1.grad_xy.y));
    half  rough = clamp(u1.roughness + half(dist_m * 0.008f), 0.04h, 0.96h);
    half  NdotL = saturate(dot(N, L)), NdotV = max(dot(N, V), 0.05h);
    half3 H = normalize(V + L), F0 = half3(0.04h);
    half3 direct = (0.96h * u0.albedo_lin * half(LOD_INV_PI) + lod_ggx_specular_h(saturate(dot(N, H)), NdotV, NdotL, saturate(dot(V, H)), rough, F0))
                 * half3(tp.light_col_mrough.xyz) * (half(tp.sun_intensity) * NdotL * lerp(0.55h, 1.0h, u1.horizon_ao));
    half2 lut_ab = fv4_sample_brdf_lut(brdf_lut, lut_samp, NdotV, rough);
    half3 env_d  = lerp(half3(0.32h, 0.25h, 0.18h), half3(0.30h, 0.48h, 0.78h), saturate(N.y * 0.5h + 0.5h));
    half3 env_s  = half3(0.36h, 0.52h, 0.80h) * (1.0h - rough * 0.72h);
    half3 amb    = fv4_eval_dual_lobe_ibl_h(lut_ab, F0, u0.albedo_lin, 0.0h, env_d, env_s) * (u1.horizon_ao * half(tp.light_dir_amb.w));
    outColor[tid.y * tp.width + tid.x] = fv4_pack_rgba8(lod_agx_h((direct + amb) * half(tp.exposure)));
}

// 4-pixel-per-thread coalesced `uint4` burst kernel for Far / VeryFar / Horizon (128B full cache-line writes!)
[shader("compute")]
[numthreads(8, 8, 1)]
public void cs_fv4_tile_shade_far(
    uint3 tid  : SV_DispatchThreadID,
    uniform Fv4TileParams tp,
    StructuredBuffer<uint4>   tileHeaders,
    Texture2D<float4>         tex0_bc7,
    SamplerState              linear_samp,
    RWStructuredBuffer<uint4> outColor4
) {
    uint px0 = tid.x * 4u, py = tid.y;
    if (px0 >= tp.width || py >= tp.height) return;
    uint tiles_x = (tp.width + 7u) >> 3u;
    uint4 hdr = tileHeaders[(py >> 3u) * tiles_x + (px0 >> 3u)];
    uint  tier   = (hdr.x >> 8u) & 0xFu;
    float dist_m = f16tof32(hdr.x >> 16u);
    half3 V = normalize(half3(tp.view_dir_mat.xyz)), L = normalize(half3(tp.light_dir_amb.xyz));
    half3 tr, inscat;
    fv4_aerial_terms_h(dist_m, V, L, half(tp.aerial_density), tr, inscat);
    half3 sun_k = half3(tp.light_col_mrough.xyz) * (half(tp.sun_intensity * LOD_INV_PI * 1.04f) * saturate(L.y));
    half3 amb_k = half3(0.3004h, 0.4754h, 0.7680h) * (0.96h * half(tp.light_dir_amb.w));
    half3 amb_c = half3(0.012h, 0.018h, 0.028h) * half(tp.light_dir_amb.w);
    uint  out_idx4 = py * (tp.width >> 2u) + tid.x;

    if (tier >= 4u) {
        half3 rad = (half3(tp.macro_alb_fov.xyz) * (sun_k + amb_k * 0.85h) + amb_c * 0.85h) * tr + inscat;
        uint c = fv4_pack_rgba8(fv4_agx_fast_far_h(rad * half(tp.exposure)));
        outColor4[out_idx4] = uint4(c, c, c, c);
        return;
    }

    float uv_step = asfloat(hdr.w);
    float2 uv0 = float2(asfloat(hdr.y), asfloat(hdr.z)) + float2(float(px0 & 7u), float(py & 7u)) * uv_step;
    uint4 pack = uint4(0u);
    float mip = (tier == 3u) ? floor(clamp(6.5f + max(dist_m - 85.0f, 0.0f) * 0.015f, 6.5f, 8.5f) + 0.5f)
                             : floor(clamp(4.0f + max(dist_m - 30.0f, 0.0f) * 0.038f, 4.0f, 5.5f) + 0.5f);
    half w_hor = half(smoothstep(220.0f, 300.0f, dist_m));
    half3 mac  = half3(tp.macro_alb_fov.xyz);
    half3 dir_k = sun_k * ((tier == 3u) ? 1.0h : 0.92h);

    for (uint k = 0u; k < 4u; ++k) {
        float2 uvw = uv0 + float2(float(k) * uv_step, 0.0f);
        half3 alb;
        if (tier == 3u) {
            float2 ur = float2(uvw.x * 0.7986355f - uvw.y * 0.6018150f, uvw.x * 0.6018150f + uvw.y * 0.7986355f) * 0.137f + float2(0.31f, 0.67f);
            half3 a0 = lod_srgb_to_linear_h(half4(tex0_bc7.SampleLevel(linear_samp, ur, mip)).rgb);
            alb = lerp(lerp(a0, mac, 0.35h), mac, w_hor);
        } else {
            float2 ur1 = float2(uvw.x * 0.7986355f - uvw.y * 0.6018150f, uvw.x * 0.6018150f + uvw.y * 0.7986355f) * 0.3713f + float2(0.37f, 0.71f);
            float2 ur2 = float2(uvw.x * 0.3255682f + uvw.y * 0.9455186f, -uvw.x * 0.9455186f + uvw.y * 0.3255682f) * 0.1437f + float2(0.19f, 0.53f);
            half3 a1 = lod_srgb_to_linear_h(half4(tex0_bc7.SampleLevel(linear_samp, ur1, mip)).rgb);
            half3 a2 = lod_srgb_to_linear_h(half4(tex0_bc7.SampleLevel(linear_samp, ur2, mip + 1.0f)).rgb);
            half2 tri = abs(frac(half2(uvw) * half2(0.04615h, 0.03661h)) * 2.0h - 1.0h);
            alb = lerp(a1, a2, lerp(0.35h, 0.65h, saturate(tri.x * 0.65h + tri.y * 0.35h)));
        }
        half3 rad = (alb * (dir_k + amb_k * 0.84h) + amb_c * 0.84h) * tr + inscat;
        uint c = fv4_pack_rgba8(fv4_agx_fast_far_h(rad * half(tp.exposure)));
        if (k == 0u) pack.x = c; else if (k == 1u) pack.y = c; else if (k == 2u) pack.z = c; else pack.w = c;
    }
    outColor4[out_idx4] = pack;
}
