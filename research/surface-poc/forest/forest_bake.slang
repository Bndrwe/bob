// Bob Dense Closed-Canopy Forest PoC — Startup GPU Procedural Atlas Baker
// Bakes 100% procedural, zero-PNG atlases once at startup:
//   1. 2048x2048 Seamless Oak/Pine Bark Atlas (reuses materials/tree_bark.slang F_v2)
//   2. 2048x2048 Seamless Forest Floor Leaf Litter Atlas (reuses forest_floor_leaf_litter.slang F_v2)
//   3. 1024x1024 2x2 Dense Foliage Sprig Atlas (Oak A, Oak B, Lush Pine Bough, Woodland Shrub)
// Targets: Metal MSL (macOS), Vulkan SPIR-V, D3D12 HLSL SM 6.0 (Windows). MIT / Apache-2.0.

module forest_bake;

import tree_bark;
import forest_floor_leaf_litter;

public struct BakeParams {
    public uint  tex_size;
    public uint  seed;
    public float span_m;
    public float _pad0;
};

static uint fb_pcg(uint v) {
    uint s = v * 747796405u + 2891336453u;
    uint w = ((s >> ((s >> 28u) + 4u)) ^ s) * 277803737u;
    return (w >> 22u) ^ w;
}

static float fb_hash21(int2 p, uint seed) {
    uint h = fb_pcg(asuint(p.x) ^ fb_pcg(asuint(p.y) ^ (seed * 0x9E3779B9u)));
    return float(h & 0x00FFFFFFu) * (1.0f / 16777216.0f);
}

static float fb_vnoise(float2 p, uint seed) {
    int2 i = int2(floor(p));
    float2 f = frac(p);
    float2 u = f * f * (3.0f - 2.0f * f);
    return lerp(lerp(fb_hash21(i, seed), fb_hash21(i + int2(1, 0), seed), u.x),
                lerp(fb_hash21(i + int2(0, 1), seed), fb_hash21(i + int2(1, 1), seed), u.x), u.y);
}

static float fb_fbm(float2 p, uint seed) {
    float v = 0.0f, a = 0.5f;
    for (int i = 0; i < 4; ++i) {
        v += a * fb_vnoise(p, seed + uint(i) * 31u);
        p = p * 2.07f + float2(7.3f, 4.1f);
        a *= 0.5f;
    }
    return v;
}

static float2 fb_rot2(float2 v, float a) {
    float s = sin(a), c = cos(a);
    return float2(c * v.x - s * v.y, s * v.x + c * v.y);
}

// =============================================================================
// 1. 2048x2048 Seamless Bark Atlas (Reuses tree_bark.slang F_v2)
// =============================================================================
[shader("compute")]
[numthreads(8, 8, 1)]
public void cs_bake_bark_atlas(
    uint3 tid : SV_DispatchThreadID,
    uniform BakeParams bp,
    RWTexture2D<float4> outBark0,
    RWTexture2D<float4> outBark1
) {
    if (tid.x >= bp.tex_size || tid.y >= bp.tex_size) return;
    float2 uv = (float2(tid.xy) + 0.5f) / float(bp.tex_size);
    float span = bp.span_m;

    TreeBarkParams tp = defaultTreeBarkParams(bp.seed);
    tp.fissure_scale_m = 0.048f;
    tp.fissure_depth_m = 0.0170f;
    tp.lichen_amount   = 0.24f;

    TreeBarkSample s0 = evalTreeBark(float3(uv.x * span, uv.y * span, 0.0f), tp);
    float3 alb = s0.albedo_linear.rgb;
    float rough = s0.roughness, h = s0.height_m, fiss = s0.semantic_masks.y;
    float2 gxy = s0.gradient_xyz_mag.xy;

    float bx = smoothstep(0.84f, 1.0f, uv.x);
    if (bx > 0.001f) {
        TreeBarkSample sx = evalTreeBark(float3((uv.x - 1.0f) * span, uv.y * span, 0.0f), tp);
        alb = lerp(alb, sx.albedo_linear.rgb, bx); rough = lerp(rough, sx.roughness, bx);
        h = lerp(h, sx.height_m, bx); gxy = lerp(gxy, sx.gradient_xyz_mag.xy, bx); fiss = lerp(fiss, sx.semantic_masks.y, bx);
    }
    float by = smoothstep(0.84f, 1.0f, uv.y);
    if (by > 0.001f) {
        TreeBarkSample sy = evalTreeBark(float3(uv.x * span, (uv.y - 1.0f) * span, 0.0f), tp);
        alb = lerp(alb, sy.albedo_linear.rgb, by); rough = lerp(rough, sy.roughness, by);
        h = lerp(h, sy.height_m, by); gxy = lerp(gxy, sy.gradient_xyz_mag.xy, by); fiss = lerp(fiss, sy.semantic_masks.y, by);
    }

    float3 n = normalize(float3(-gxy.x * 1.35f, -gxy.y * 1.35f, 1.0f));
    outBark0[tid.xy] = float4(saturate(alb), saturate(rough));
    outBark1[tid.xy] = float4(n.x, n.y, h, saturate(fiss));
}

// =============================================================================
// 2. 2048x2048 Seamless Forest Floor Leaf Litter Atlas (Reuses forest_floor_leaf_litter.slang)
// =============================================================================
[shader("compute")]
[numthreads(8, 8, 1)]
public void cs_bake_floor_atlas(
    uint3 tid : SV_DispatchThreadID,
    uniform BakeParams bp,
    RWTexture2D<float4> outFloor0,
    RWTexture2D<float4> outFloor1
) {
    if (tid.x >= bp.tex_size || tid.y >= bp.tex_size) return;
    float2 uv = (float2(tid.xy) + 0.5f) / float(bp.tex_size);
    float span = bp.span_m;

    ForestFloorParams fp = defaultForestFloorParams(bp.seed + 71u);
    fp.leaf_scale_m  = 0.110f;
    fp.leaf_density  = 0.95f;
    fp.moisture      = 0.60f;
    fp.autumn_warmth = 0.84f;

    ForestFloorSample s0 = evalForestFloor(float3(uv.x * span, uv.y * span, 0.0f), fp);
    float3 alb = s0.albedo_linear.rgb;
    float rough = s0.roughness, h = s0.height_m, cav = s0.semantic_masks.w;
    float2 gxy = s0.gradient_xyz_mag.xy;

    float bx = smoothstep(0.84f, 1.0f, uv.x);
    if (bx > 0.001f) {
        ForestFloorSample sx = evalForestFloor(float3((uv.x - 1.0f) * span, uv.y * span, 0.0f), fp);
        alb = lerp(alb, sx.albedo_linear.rgb, bx); rough = lerp(rough, sx.roughness, bx);
        h = lerp(h, sx.height_m, bx); gxy = lerp(gxy, sx.gradient_xyz_mag.xy, bx); cav = lerp(cav, sx.semantic_masks.w, bx);
    }
    float by = smoothstep(0.84f, 1.0f, uv.y);
    if (by > 0.001f) {
        ForestFloorSample sy = evalForestFloor(float3(uv.x * span, (uv.y - 1.0f) * span, 0.0f), fp);
        alb = lerp(alb, sy.albedo_linear.rgb, by); rough = lerp(rough, sy.roughness, by);
        h = lerp(h, sy.height_m, by); gxy = lerp(gxy, sy.gradient_xyz_mag.xy, by); cav = lerp(cav, sy.semantic_masks.w, by);
    }

    float3 n = normalize(float3(-gxy.x * 1.20f, -gxy.y * 1.20f, 1.0f));
    outFloor0[tid.xy] = float4(saturate(alb), saturate(rough));
    outFloor1[tid.xy] = float4(n.x, n.y, h, saturate(cav));
}

// =============================================================================
// 3. 1024x1024 2x2 Dense Foliage Sprig Atlas (28-leaf Oak A/B, Lush Pine Bough, Shrub)
// =============================================================================
struct LeafEval {
    float  alpha;
    float3 albedo;
    float2 normal_xy;
    float  roughness;
    float  sss_thick;
};

static void eval_lobed_oak_leaf(
    float2 p, float len, float wid, float tone, uint seed,
    inout LeafEval best, inout float best_z, float z_layer
) {
    if (p.y < -0.01f || p.y > len * 1.04f || abs(p.x) > wid * 1.15f) return;
    float t = clamp(p.y / len, 0.0f, 1.0f);
    float base_env = sin(pow(t, 0.74f) * 3.1415926f);
    float lobes = 1.0f + 0.36f * sin(t * 22.0f - 1.1f) * smoothstep(0.08f, 0.28f, t) * (1.0f - smoothstep(0.84f, 1.0f, t));
    float half_w = wid * 0.50f * base_env * lobes;
    float ax = abs(p.x);
    float edge_d = half_w - ax;
    if (edge_d < -0.005f) return;
    float mask = smoothstep(-0.004f, 0.006f, edge_d);
    if (mask < 0.05f || z_layer < best_z) return;

    float midrib = exp(-pow(ax / (wid * 0.045f), 2.0f)) * (1.0f - t * 0.62f);
    float vein_coord = (p.y - ax * 1.18f) * 78.0f;
    float vein_rib = pow(saturate(1.0f - abs(sin(vein_coord))), 6.0f) * smoothstep(0.06f, 0.24f, t) * (1.0f - smoothstep(0.88f, 1.0f, t));
    float micro = fb_fbm(p * 64.0f + float2(tone * 11.0f, 3.0f), seed);

    // Photographic natural oak foliage palette (linear sRGB: deep forest/olive green, ZERO lime neon!)
    // ~10% subtle warm ochre/dried leaves mixed naturally into clusters
    float3 c_deep  = float3(0.012f, 0.036f, 0.009f);
    float3 c_mid   = float3(0.028f, 0.062f, 0.014f);
    float3 c_olive = float3(0.054f, 0.074f, 0.016f);
    float3 c_dry   = float3(0.115f, 0.078f, 0.020f);
    float3 col = lerp(c_deep, c_mid, saturate(tone * 0.85f + 0.15f * t));
    col = lerp(col, c_olive, smoothstep(0.55f, 1.0f, tone) * (0.35f + 0.50f * t));
    float dry_mix = smoothstep(0.88f, 0.96f, frac(tone * 3.71f + float(seed & 15u) * 0.0625f));
    col = lerp(col, c_dry, dry_mix * 0.85f);
    // Crisp dark edge AO + natural midrib/vein highlight
    float edge_ao = smoothstep(0.0f, 0.018f, edge_d);
    col *= (0.68f + 0.32f * edge_ao);
    col = lerp(col, col * 1.42f + float3(0.014f, 0.018f, 0.004f), saturate(midrib * 0.72f + vein_rib * 0.34f));
    col *= (0.80f + 0.36f * micro);
    col *= lerp(0.52f, 1.08f, saturate(z_layer));

    float nx = sign(p.x) * (0.34f * (ax / max(half_w, 0.008f)) - 0.38f * midrib * sign(p.x) + 0.22f * cos(vein_coord));
    float ny = -0.22f * (t - 0.45f) + 0.16f * cos(vein_coord);
    float sss = saturate(0.76f - 0.42f * midrib - 0.18f * vein_rib + 0.14f * t);
    float rough = clamp(0.38f + 0.16f * micro + 0.12f * midrib, 0.36f, 0.58f);

    best_z = z_layer;
    best.alpha = max(best.alpha, mask);
    best.albedo = lerp(best.albedo, col, mask);
    best.normal_xy = lerp(best.normal_xy, float2(nx, ny), mask);
    best.roughness = lerp(best.roughness, rough, mask);
    best.sss_thick = lerp(best.sss_thick, sss, mask);
}

static void draw_twig_seg(float2 luv, float2 a, float2 b, float rad, inout LeafEval ev, inout float best_z) {
    float2 pa = luv - a, ba = b - a;
    float h = clamp(dot(pa, ba) / max(dot(ba, ba), 1e-6f), 0.0f, 1.0f);
    float d = length(pa - ba * h);
    float w = rad * lerp(1.0f, 0.42f, h);
    if (d < w && 0.12f >= best_z) {
        best_z = 0.12f;
        ev.alpha = 1.0f;
        ev.albedo = float3(0.068f, 0.048f, 0.028f);
        ev.normal_xy = float2(0.0f, 0.0f);
        ev.roughness = 0.86f;
        ev.sss_thick = 0.02f;
    }
}

[shader("compute")]
[numthreads(8, 8, 1)]
public void cs_bake_leaf_atlas(
    uint3 tid : SV_DispatchThreadID,
    uniform BakeParams bp,
    RWTexture2D<float4> outLeaf0,
    RWTexture2D<float4> outLeaf1
) {
    if (tid.x >= bp.tex_size || tid.y >= bp.tex_size) return;
    float2 uv = (float2(tid.xy) + 0.5f) / float(bp.tex_size);
    int qx = (uv.x >= 0.5f) ? 1 : 0;
    int qy = (uv.y >= 0.5f) ? 1 : 0;
    int quad = qy * 2 + qx;
    float2 luv = frac(uv * 2.0f);

    LeafEval ev;
    ev.alpha = 0.0f; ev.albedo = float3(0.038f, 0.088f, 0.016f);
    ev.normal_xy = float2(0.0f, 0.0f); ev.roughness = 0.40f; ev.sss_thick = 0.65f;
    float best_z = -1.0f;

    // Forked woody branchlet skeleton inside sprig
    draw_twig_seg(luv, float2(0.50f, 0.03f), float2(0.50f, 0.82f), 0.011f, ev, best_z);
    draw_twig_seg(luv, float2(0.50f, 0.28f), float2(0.22f, 0.56f), 0.007f, ev, best_z);
    draw_twig_seg(luv, float2(0.50f, 0.34f), float2(0.78f, 0.62f), 0.007f, ev, best_z);
    draw_twig_seg(luv, float2(0.50f, 0.56f), float2(0.28f, 0.78f), 0.006f, ev, best_z);
    draw_twig_seg(luv, float2(0.50f, 0.60f), float2(0.72f, 0.82f), 0.006f, ev, best_z);

    if (quad <= 1) {
        // Dense Oak Leaf Cluster Sprig (28 realistic overlapping lobed oak leaves!)
        for (int i = 0; i < 28; ++i) {
            float fi = float(i);
            float h0 = frac(sin(fi * 12.9898f + float(quad) * 41.3f) * 43758.5453f);
            float h1 = frac(sin(fi * 78.233f + float(quad) * 19.7f) * 24634.6345f);
            float h2 = frac(sin(fi * 37.719f + float(quad) * 73.1f) * 19283.4712f);
            // Distribute leaves along the central stem and 4 lateral shoots
            float branch_sel = frac(fi * 0.21f);
            float t = 0.14f + 0.72f * (fi / 27.0f);
            float side = ((i % 2) == 0) ? -1.0f : 1.0f;
            float spread = sin(t * 3.14159f) * 0.30f;
            float2 orig = float2(0.50f + side * spread * (0.35f + 0.65f * h0), 0.12f + t * 0.72f + (h1 - 0.5f) * 0.08f);
            float ang = side * (0.35f + 0.85f * h1) * (1.0f - 0.35f * t) + (h2 - 0.5f) * 0.45f;
            float llen = lerp(0.165f, 0.215f, h2) * (1.0f - 0.15f * branch_sel);
            float lwid = llen * 0.62f;
            eval_lobed_oak_leaf(fb_rot2(luv - orig, ang), llen, lwid, frac(h0 * 0.6f + t * 0.4f), bp.seed + uint(i) * 17u, ev, best_z, 0.18f + fi * 0.028f);
        }
    } else if (quad == 2) {
        // Dense Evergreen Pine Bough (cool dark blue-green conifer, clearly distinct from olive oaks!)
        ev.albedo = float3(0.008f, 0.028f, 0.018f);
        for (int s = 0; s < 5; ++s) {
            float fs = float(s);
            float2 b_orig = (s == 0) ? float2(0.50f, 0.08f) :
                            ((s == 1) ? float2(0.48f, 0.26f) :
                            ((s == 2) ? float2(0.52f, 0.32f) :
                            ((s == 3) ? float2(0.48f, 0.52f) : float2(0.52f, 0.56f))));
            float b_ang = (s == 0) ? 0.0f : ((s % 2 == 1) ? -0.62f : 0.62f);
            float b_len = (s == 0) ? 0.78f : 0.42f;
            float2 b_dir = float2(sin(b_ang), cos(b_ang));
            for (int i = 0; i < 24; ++i) {
                float t = float(i) / 23.0f;
                float side = (i % 2 == 0) ? -1.0f : 1.0f;
                float2 orig = b_orig + b_dir * (t * b_len);
                float ang = b_ang + side * (0.42f + 0.48f * frac(float(i * 7 + s * 13) * 0.19f)) * (1.0f - 0.35f * t);
                float2 lp = fb_rot2(luv - orig, ang);
                float nlen = lerp(0.18f, 0.11f, t);
                float nwid = 0.0115f * (1.0f - 0.42f * saturate(lp.y / nlen));
                if (lp.y >= 0.0f && lp.y <= nlen && abs(lp.x) <= nwid) {
                    float m = smoothstep(nwid, nwid * 0.25f, abs(lp.x)) * smoothstep(nlen, nlen * 0.82f, lp.y);
                    float zl = 0.20f + fs * 0.14f + t * 0.12f;
                    if (m > 0.15f && zl >= best_z) {
                        best_z = zl;
                        float nt = frac(float(i * 11 + s * 5) * 0.23f);
                        float3 pcol = lerp(float3(0.007f, 0.024f, 0.017f), float3(0.020f, 0.048f, 0.028f), nt);
                        pcol *= (0.72f + 0.44f * saturate(lp.y / nlen));
                        ev.alpha = max(ev.alpha, m);
                        ev.albedo = lerp(ev.albedo, pcol, m);
                        ev.normal_xy = float2(lp.x / max(nwid, 0.002f) * 0.6f, -0.15f);
                        ev.roughness = 0.44f;
                        ev.sss_thick = 0.35f;
                    }
                }
            }
        }
    } else {
        // Understory Woodland Fern Frond (44 delicate dark moss-green pinnae along slender rachis)
        ev.albedo = float3(0.014f, 0.036f, 0.010f);
        for (int i = 0; i < 44; ++i) {
            float fi = float(i);
            float t = fi / 43.0f;
            float side = (i % 2 == 0) ? -1.0f : 1.0f;
            float2 orig = float2(0.50f + side * 0.010f, 0.05f + t * 0.88f);
            float ang = side * lerp(1.24f, 0.42f, t);
            float env = sin(pow(t, 0.72f) * 3.14159f);
            float llen = lerp(0.05f, 0.26f, env);
            eval_lobed_oak_leaf(fb_rot2(luv - orig, ang), llen, llen * 0.26f, 0.08f + 0.32f * t, bp.seed + 500u + uint(i) * 19u, ev, best_z, 0.18f + fi * 0.018f);
        }
    }

    outLeaf0[tid.xy] = float4(saturate(ev.albedo), saturate(ev.alpha));
    outLeaf1[tid.xy] = float4(ev.normal_xy.x, ev.normal_xy.y, saturate(ev.roughness), saturate(ev.sss_thick));
}
