// Bob Procedural Biome Generation — Onda 4: Data-Driven Botanical & Natural Prop Shading
// Reuses tree_bark.slang, granite.slang, moss_groundcover.slang, and alpine_snow.slang via startup
// 512x512 GPU-baked LUTs (0 semantic duplication, 0 PNGs on disk). Top-coat driven by BiomeRecipe.
// Targets: Metal MSL (macOS), Vulkan SPIR-V, D3D12 HLSL SM 6.0 (Windows). MIT/Apache-2.0.

module biome_props_shading;

import biome_field;
import biome_recipe;
import moss_r3_bridge;
import tree_bark;
import granite;
import surface_lod;

public struct PropMatBakeParams {
    public uint tex_size, seed, mat_id, _pad0; // mat_id: 0=tree_bark, 1=granite, 2=moss, 5=alpine_snow
};

public struct PropShadeResult {
    public float3 albedo;
    public float  roughness;
    public float3 normal_w;
    public float3 sss_col;
    public float3 sheen_col;
    public float  ao_mult;
};

static float bps_fast_noise(float2 p) {
    float2 i = floor(p), f = frac(p);
    f = f * f * (3.0f - 2.0f * f);
    float a = frac(sin(dot(i, float2(127.1f, 311.7f))) * 43758.5453f);
    float b = frac(sin(dot(i + float2(1.0f, 0.0f), float2(127.1f, 311.7f))) * 43758.5453f);
    float c = frac(sin(dot(i + float2(0.0f, 1.0f), float2(127.1f, 311.7f))) * 43758.5453f);
    float d = frac(sin(dot(i + float2(1.0f, 1.0f), float2(127.1f, 311.7f))) * 43758.5453f);
    return lerp(lerp(a, b, f.x), lerp(c, d, f.x), f.y);
}

static float3 bps_perturb_normal(float3 N, float3 grad, float strength) {
    float3 t_grad = grad - N * dot(grad, N);
    return normalize(N - t_grad * strength);
}

// Startup GPU bake: evaluates real tree_bark, granite, moss_groundcover, or alpine_snow ONCE!
[shader("compute")] [numthreads(8, 8, 1)]
public void cs_bake_prop_materials(
    uint3 tid : SV_DispatchThreadID,
    ConstantBuffer<PropMatBakeParams> bp,
    RWTexture2D<float4> out_tex0,
    RWTexture2D<float4> out_tex1
) {
    if (tid.x >= bp.tex_size || tid.y >= bp.tex_size) return;
    float2 uv = (float2(tid.xy) + 0.5f) / float(bp.tex_size);
    if (bp.mat_id == 0u) {
        TreeBarkParams tbp = defaultTreeBarkParams(bp.seed ^ 0x7B4Bu);
        tbp.fissure_scale_m = 0.048f; tbp.lichen_amount = 0.30f;
        TreeBarkSample tb = evalTreeBark(float3(uv.x * 0.68f, uv.y * 0.68f, 0.0f), tbp);
        out_tex0[tid.xy] = float4(lod_linear_to_srgb(tb.albedo_linear.rgb), tb.roughness);
        out_tex1[tid.xy] = float4(tb.gradient_xyz_mag.xyz * 0.5f + 0.5f, tb.semantic_masks.w);
    } else if (bp.mat_id == 1u) {
        GraniteParams gp = defaultGraniteParams(bp.seed ^ 0x98A4u);
        gp.fracture_scale_m = 0.14f; gp.warmth = 0.55f;
        GraniteSample gs = evalGranite(float3(uv.x * 0.52f, uv.y * 0.52f, 0.0f), gp);
        out_tex0[tid.xy] = float4(lod_linear_to_srgb(gs.albedo_linear.rgb), gs.roughness);
        out_tex1[tid.xy] = float4(gs.gradient_xyz_mag.xyz * 0.5f + 0.5f, gs.semantic_masks.w);
    } else if (bp.mat_id == BMAT_ALPINE_SNOW) {
        AlpineSnowSample sn = bridge_eval_alpine_snow(uv, bp.seed ^ 0x5A0Fu);
        out_tex0[tid.xy] = float4(lod_linear_to_srgb(sn.albedo), sn.roughness);
        out_tex1[tid.xy] = float4(saturate(sn.grad_xz.x * 0.5f + 0.5f), saturate(sn.grad_xz.z * 0.5f + 0.5f), sn.ao, 1.0f);
    } else {
        MossParams mp = defaultMossParams(bp.seed ^ 0x6055u);
        mp.cushion_scale_m = 0.11f; mp.moss_coverage = 0.92f; mp.moisture = 0.66f;
        MossSample ms = evalMoss(float3(uv.x * 0.50f, uv.y * 0.50f, 0.0f), mp);
        float ml = dot(ms.albedo_linear.rgb, float3(0.2126f, 0.7152f, 0.0722f));
        float3 olive = lerp(float3(ml), ms.albedo_linear.rgb, 0.60f) * float3(0.76f, 0.82f, 0.44f);
        out_tex0[tid.xy] = float4(lod_linear_to_srgb(olive), max(ms.roughness, 0.86f));
        out_tex1[tid.xy] = float4(ms.gradient_xyz_mag.x * 0.5f + 0.5f, ms.gradient_xyz_mag.y * 0.5f + 0.5f, ms.semantic_masks.w, 1.0f);
    }
}

public PropShadeResult eval_prop_surface(
    uint arch, float3 world_pos, float3 N_in, float3 V, float3 root_albedo,
    float4 part_uv, float tint, float ly, uint seed, BiomeRecipe rec,
    Texture2D<float4> bark_t0, Texture2D<float4> bark_t1,
    Texture2D<float4> gran_t0, Texture2D<float4> gran_t1,
    Texture2D<float4> top_t0,  Texture2D<float4> top_t1,
    SamplerState rep_samp
) {
    float part = part_uv.x, pu = part_uv.y, pv = part_uv.z, sss_m = part_uv.w;
    float snow_f = saturate(rec.particle_col_snow.w);
    PropShadeResult r = { float3(0.05f, 0.08f, 0.025f), 0.68f, N_in, float3(0.0f), float3(0.0f), 1.0f };

    if (arch == 0u) {
        float micro = bps_fast_noise(world_pos.xz * 26.0f);
        float vein = 0.5f + 0.5f * sin(pu * 24.0f + pv * 6.0f);
        float midrib = exp(-pow((pu - 0.5f) * 9.0f, 2.0f));
        if (part < 0.5f) {
            r.albedo = lerp(float3(0.042f, 0.036f, 0.015f), float3(0.068f, 0.052f, 0.020f), pv) * (0.85f + 0.25f * micro);
            r.roughness = 0.80f; r.sss_col = float3(0.03f, 0.04f, 0.01f) * 0.22f;
        } else if (part > 1.5f) {
            float3 dry_base = lerp(float3(0.095f, 0.068f, 0.020f), float3(0.145f, 0.105f, 0.028f), tint);
            r.albedo = lerp(dry_base, float3(0.185f, 0.128f, 0.036f), smoothstep(0.15f, 0.90f, pv)) * (0.80f + 0.32f * micro);
            r.roughness = clamp(0.68f + (micro - 0.5f) * 0.12f, 0.60f, 0.78f);
            r.sss_col = float3(0.14f, 0.11f, 0.025f) * sss_m * 0.45f;
        } else {
            float3 base_f = lerp(float3(0.013f, 0.030f, 0.008f), float3(0.022f, 0.040f, 0.011f), tint);
            float3 mid_f  = lerp(float3(0.028f, 0.056f, 0.013f), float3(0.044f, 0.068f, 0.016f), tint);
            float3 frond  = lerp(base_f, mid_f, smoothstep(0.08f, 0.78f, pv));
            frond = lerp(frond, float3(0.088f, 0.076f, 0.022f), smoothstep(0.72f, 1.0f, pv) * (0.24f + 0.34f * tint));
            frond = lerp(frond, frond * 1.18f + float3(0.008f, 0.010f, 0.002f), midrib * 0.35f);
            r.albedo = frond * (0.82f + 0.32f * micro) * lerp(0.88f, 1.08f, vein * 0.55f + pu * 0.45f);
            r.roughness = clamp(lerp(0.72f, 0.56f, vein) + (micro - 0.5f) * 0.12f, 0.55f, 0.75f);
            r.sss_col = float3(0.085f, 0.155f, 0.024f) * sss_m * 0.65f;
        }
        r.albedo = lerp(root_albedo * 0.78f, r.albedo, smoothstep(0.0f, 0.24f, ly + pv * 0.32f));

    } else if (arch == 1u) {
        float micro = bps_fast_noise(world_pos.xz * 30.0f);
        float v_coord = pu + pv * 0.24f;
        float chevron = smoothstep(0.38f, 0.49f, v_coord) * smoothstep(0.64f, 0.53f, v_coord);
        float crease  = exp(-pv * pv * 18.0f);
        float3 c_dark = lerp(float3(0.014f, 0.036f, 0.009f), float3(0.024f, 0.048f, 0.012f), tint);
        float3 c_edge = lerp(float3(0.030f, 0.062f, 0.015f), float3(0.048f, 0.074f, 0.019f), tint);
        float3 leaf_c = lerp(c_dark, c_edge, smoothstep(0.12f, 0.90f, pu));
        float3 silver_v = lerp(leaf_c * 1.85f, float3(0.21f, 0.25f, 0.16f), 0.68f);
        leaf_c = lerp(leaf_c, silver_v, chevron * (0.68f + 0.22f * tint)) * lerp(0.84f, 1.0f, 1.0f - crease * 0.35f);
        r.albedo = (part < 0.5f) ? float3(0.028f, 0.042f, 0.013f) : leaf_c * (0.86f + 0.28f * micro);
        r.albedo = lerp(root_albedo * 0.84f, r.albedo, smoothstep(0.0f, 0.20f, ly + 0.16f));
        r.roughness = (part < 0.5f) ? 0.78f : clamp(0.62f - chevron * 0.08f + (micro - 0.5f) * 0.14f, 0.55f, 0.75f);
        r.sss_col = float3(0.080f, 0.148f, 0.024f) * sss_m * 0.52f;

    } else if (arch == 2u) {
        float spot_n = bf_fbm2(world_pos.xz * 48.0f + float2(tint * 7.0f, pv * 3.0f), seed ^ 0x4D55u);
        float spots  = smoothstep(0.56f, 0.74f, spot_n);
        float fiber  = 0.5f + 0.5f * sin(pu * 34.0f + spot_n * 5.0f);
        if (part < 0.5f) {
            r.albedo = float3(0.40f, 0.34f, 0.25f) * lerp(0.84f, 1.08f, fiber) * (0.88f + 0.18f * spot_n); r.roughness = 0.76f;
        } else if (part < 1.5f) {
            float3 cap_ctr = lerp(float3(0.10f, 0.050f, 0.019f), float3(0.18f, 0.090f, 0.032f), tint);
            float3 cap_rim = lerp(float3(0.24f, 0.155f, 0.072f), float3(0.34f, 0.215f, 0.098f), tint);
            r.albedo = lerp(lerp(cap_ctr, cap_rim, smoothstep(0.16f, 0.94f, pu)), float3(0.44f, 0.36f, 0.24f), spots * 0.48f);
            r.roughness = clamp(lerp(0.58f, 0.30f, smoothstep(0.76f, 0.12f, pu)) + spots * 0.12f, 0.28f, 0.74f);
            r.sss_col = float3(0.22f, 0.13f, 0.042f) * 0.36f;
        } else {
            float gills = 0.5f + 0.5f * sin(pv * 160.0f);
            r.albedo = lerp(float3(0.055f, 0.038f, 0.024f), float3(0.135f, 0.098f, 0.062f), gills * 0.75f + pu * 0.25f); r.roughness = 0.88f;
        }
        r.albedo = lerp(root_albedo, r.albedo, smoothstep(0.0f, 0.16f, ly + 0.10f));

    } else if (arch == 3u) {
        if (part < 0.5f) { r.albedo = float3(0.026f, 0.052f, 0.015f); r.roughness = 0.72f; }
        else if (part < 1.5f) { r.albedo = float3(0.022f, 0.056f, 0.014f); r.roughness = 0.62f; r.sss_col = float3(0.08f, 0.15f, 0.024f) * 0.45f; }
        else if (part < 2.5f) {
            float3 cream_w = lerp(float3(0.66f, 0.64f, 0.54f), float3(0.86f, 0.84f, 0.74f), pu);
            float3 pale_y  = lerp(float3(0.72f, 0.66f, 0.36f), float3(0.90f, 0.84f, 0.52f), pu);
            float3 alp_bl  = lerp(float3(0.42f, 0.48f, 0.74f), float3(0.76f, 0.80f, 0.92f), pu);
            r.albedo = lerp(lerp(cream_w, pale_y, smoothstep(0.55f, 0.92f, tint)), lerp(cream_w, alp_bl, smoothstep(0.40f, 0.85f, tint)), snow_f);
            r.roughness = 0.50f;
            r.sss_col = lerp(float3(0.45f, 0.42f, 0.30f), float3(0.52f, 0.46f, 0.22f), tint) * 0.62f;
        } else {
            r.albedo = float3(0.64f, 0.44f, 0.045f); r.roughness = 0.64f; r.sss_col = float3(0.28f, 0.18f, 0.02f) * 0.30f;
        }

    } else if (arch == 4u) {
        float grain = bf_fbm2(world_pos.xz * 24.0f, seed ^ 0x4B41u);
        float3 bark = lerp(float3(0.045f, 0.030f, 0.019f), float3(0.105f, 0.072f, 0.044f), grain * 0.7f + tint * 0.3f);
        bark = lerp(bark, bark * float3(1.22f, 1.25f, 1.32f), snow_f * 0.55f); // weathered bleached alpine deadwood
        float top_t = smoothstep(rec.terrain_cover_rules.x, rec.terrain_cover_rules.y, N_in.y) * smoothstep(0.48f, 0.78f, grain);
        float3 top_c = lerp(float3(0.048f, 0.066f, 0.020f), float3(0.80f, 0.84f, 0.88f), snow_f);
        r.albedo = lerp(bark, top_c, top_t * 0.58f);
        r.albedo = lerp(root_albedo * 0.80f, r.albedo, smoothstep(0.0f, 0.14f, ly + 0.08f));
        r.roughness = lerp(0.90f, 0.78f, top_t);

    } else if (arch == 5u) {
        float grain = bf_fbm2(world_pos.xz * 28.0f, seed ^ 0x5EBBu);
        r.albedo = lerp(float3(0.14f, 0.15f, 0.16f), float3(0.20f, 0.18f, 0.14f), tint) * (0.78f + 0.42f * grain);
        r.albedo = lerp(root_albedo * 0.90f, r.albedo, smoothstep(0.0f, 0.22f, ly + 0.05f));
        r.roughness = clamp(0.68f + (grain - 0.5f) * 0.22f, 0.48f, 0.92f);

    } else if (arch == 6u) {
        // PROP_FALLEN_LOG: tree_bark + BiomeRecipe top-coat (moss in Forest, alpine snow on N.y > 0.65 in Alpine)
        float base_damp = 1.0f - smoothstep(0.02f, 0.38f, ly);
        if (part > 1.5f) {
            float spl = bf_fbm2(world_pos.xz * 32.0f + float2(world_pos.y * 18.0f, tint * 5.0f), seed ^ 0x5B17u);
            r.albedo = lerp(float3(0.12f, 0.082f, 0.044f), float3(0.24f, 0.175f, 0.098f), spl) * (0.85f + 0.25f * tint);
            r.roughness = clamp(0.86f - base_damp * 0.14f, 0.65f, 0.94f);
        } else {
            float2 b_uv = float2(pu * 1.15f + tint * 0.7f, pv * 2.45f + tint * 1.1f);
            float4 b0 = bark_t0.Sample(rep_samp, b_uv), b1 = bark_t1.Sample(rep_samp, b_uv);
            float3 bark_tint = lerp(lerp(float3(0.68f, 0.60f, 0.50f), float3(0.88f, 0.78f, 0.66f), tint),
                                    float3(0.76f, 0.76f, 0.78f), snow_f * 0.55f);
            r.albedo = float3(lod_srgb_to_linear_h(half3(b0.rgb))) * bark_tint;
            r.roughness = b0.a;
            r.normal_w = bps_perturb_normal(N_in, b1.xyz * 2.0f - 1.0f, 0.60f);

            float top_n = bps_fast_noise(world_pos.xz * 2.8f + float2(tint * 5.0f, -2.1f));
            float top_m = smoothstep(rec.terrain_cover_rules.x, rec.terrain_cover_rules.y, N_in.y) * smoothstep(0.28f, 0.64f, top_n);
            if (top_m > 0.02f) {
                float2 m_uv = world_pos.xz * 1.85f;
                float4 m0 = top_t0.Sample(rep_samp, m_uv), m1 = top_t1.Sample(rep_samp, m_uv);
                r.albedo = lerp(r.albedo, float3(lod_srgb_to_linear_h(half3(m0.rgb))), top_m);
                r.roughness = lerp(r.roughness, m0.a, top_m);
                float3 mg = float3(m1.x * 2.0f - 1.0f, 0.0f, m1.y * 2.0f - 1.0f);
                r.normal_w = normalize(lerp(r.normal_w, bps_perturb_normal(N_in, mg, 0.55f), top_m));
                r.sheen_col = moss_charlie_sheen_fuzz(max(dot(r.normal_w, V), 0.05f), 0.86f, float3(0.14f, 0.20f, 0.055f)) * top_m * (1.0f - snow_f);
            }
        }
        r.albedo *= lerp(1.0f, 0.48f, base_damp);
        r.roughness = lerp(r.roughness, max(r.roughness * 0.72f, 0.42f), base_damp);
        r.ao_mult = lerp(1.0f, 0.46f, base_damp);

    } else {
        // PROP_BOULDER (arch 7): Triplanar granite + lichen + BiomeRecipe top-coat (moss in Forest, snow on N.y > 0.65 in Alpine!)
        float base_damp = 1.0f - smoothstep(0.02f, 0.34f, pv);
        float3 aw = abs(N_in); aw = aw / max(aw.x + aw.y + aw.z, 1e-4f);
        float3 gp_m = world_pos * 1.85f + float3(tint * 1.7f, tint * 0.9f, tint * 2.3f);
        float4 g0 = gran_t0.Sample(rep_samp, gp_m.zy) * aw.x + gran_t0.Sample(rep_samp, gp_m.xz) * aw.y + gran_t0.Sample(rep_samp, gp_m.xy) * aw.z;
        float4 g1 = gran_t1.Sample(rep_samp, gp_m.zy) * aw.x + gran_t1.Sample(rep_samp, gp_m.xz) * aw.y + gran_t1.Sample(rep_samp, gp_m.xy) * aw.z;
        float3 rock_tint = lerp(lerp(float3(0.74f, 0.72f, 0.68f), float3(0.94f, 0.86f, 0.74f), tint),
                                lerp(float3(0.62f, 0.66f, 0.72f), float3(0.78f, 0.78f, 0.80f), tint), snow_f);
        r.albedo = float3(lod_srgb_to_linear_h(half3(g0.rgb))) * rock_tint;
        r.roughness = g0.a;
        r.normal_w = bps_perturb_normal(N_in, g1.xyz * 2.0f - 1.0f, 0.55f);

        float lich_n = bps_fast_noise(world_pos.xz * 5.2f + float2(world_pos.y * 4.5f, tint * 3.7f));
        float lich_m = smoothstep(0.62f, 0.80f, lich_n) * smoothstep(0.15f, 0.65f, N_in.y) * (1.0f - snow_f * 0.65f);
        r.albedo = lerp(r.albedo, float3(0.28f, 0.31f, 0.23f), lich_m * 0.50f);
        r.roughness = lerp(r.roughness, 0.92f, lich_m * 0.6f);

        float top_n = bps_fast_noise(world_pos.xz * 3.0f + float2(-2.4f, tint * 6.1f));
        float top_m = smoothstep(rec.terrain_cover_rules.x, rec.terrain_cover_rules.y, N_in.y) * smoothstep(lerp(0.32f, 0.22f, snow_f), 0.68f, top_n);
        if (top_m > 0.02f) {
            float2 m_uv = world_pos.xz * 1.95f;
            float4 m0 = top_t0.Sample(rep_samp, m_uv), m1 = top_t1.Sample(rep_samp, m_uv);
            r.albedo = lerp(r.albedo, float3(lod_srgb_to_linear_h(half3(m0.rgb))), top_m);
            r.roughness = lerp(r.roughness, m0.a, top_m);
            float3 mg = float3(m1.x * 2.0f - 1.0f, 0.0f, m1.y * 2.0f - 1.0f);
            r.normal_w = normalize(lerp(r.normal_w, bps_perturb_normal(N_in, mg, 0.50f), top_m));
            r.sheen_col = moss_charlie_sheen_fuzz(max(dot(r.normal_w, V), 0.05f), 0.86f, float3(0.13f, 0.19f, 0.052f)) * top_m * (1.0f - snow_f);
        }
        r.albedo *= lerp(1.0f, 0.50f, base_damp);
        r.roughness = lerp(r.roughness, max(r.roughness * 0.70f, 0.40f), base_damp);
        r.ao_mult = lerp(1.0f, 0.46f, base_damp);
    }
    return r;
}
