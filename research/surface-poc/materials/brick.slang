// Aethera Procedural Material Surface Research — Worker E / Iteration 2b (Photographic Brick)
// Kiln-Fired Clay Brick Masonry: heavy hand-molded clay surface grit, deep firing pores,
// rich kiln-burn mottling & efflorescence, chipped edges, and Nyquist-clean coarse sandy mortar.
// License: MIT / Apache-2.0. Zero external textures.

module brick;

public struct BrickParams {
    public uint  seed;
    public float brick_length_m;
    public float brick_height_m;
    public float brick_depth_m;
    public float mortar_joint_m;
    public float mortar_depth_m;
    public float edge_chip;
    public float grad_eps_m;
};

public struct BrickSample {
    public float  height_m;
    public float  roughness;
    public float  metallic;
    public float  _pad0;
    public float4 gradient_xyz_mag;
    public float4 albedo_linear;
    public float4 semantic_masks;
};

public BrickParams defaultBrickParams(uint seed) {
    BrickParams p;
    p.seed = seed;
    p.brick_length_m = 0.2150;
    p.brick_height_m = 0.0650;
    p.brick_depth_m  = 0.1025;
    p.mortar_joint_m = 0.0100;
    p.mortar_depth_m = 0.0125;
    p.edge_chip      = 0.82;
    p.grad_eps_m     = 0.00035;
    return p;
}

static uint3 pcg3d(uint3 v) {
    v = v * 1664525u + 1013904223u;
    v.x += v.y * v.z; v.y += v.z * v.x; v.z += v.x * v.y;
    v ^= (v >> 16u);
    v.x += v.y * v.z; v.y += v.z * v.x; v.z += v.x * v.y;
    return v;
}

static float3 hash3f(int3 cell, uint seed) {
    uint3 u = uint3(asuint(cell.x), asuint(cell.y), asuint(cell.z));
    u ^= uint3(seed * 0x9E3779B9u, seed * 0x85EBCA6Bu, seed * 0xC2B2AE35u);
    return float3(pcg3d(u)) * (1.0 / 4294967296.0);
}

static float3 quintic(float3 t) {
    return t * t * t * (t * (t * 6.0 - 15.0) + 10.0);
}

static float gradNoise3D(float3 p, uint seed) {
    int3 i = int3(floor(p));
    float3 f = frac(p);
    float3 u = quintic(f);

    float n000 = dot(hash3f(i + int3(0, 0, 0), seed) * 2.0 - 1.0, f - float3(0, 0, 0));
    float n100 = dot(hash3f(i + int3(1, 0, 0), seed) * 2.0 - 1.0, f - float3(1, 0, 0));
    float n010 = dot(hash3f(i + int3(0, 1, 0), seed) * 2.0 - 1.0, f - float3(0, 1, 0));
    float n110 = dot(hash3f(i + int3(1, 1, 0), seed) * 2.0 - 1.0, f - float3(1, 1, 0));
    float n001 = dot(hash3f(i + int3(0, 0, 1), seed) * 2.0 - 1.0, f - float3(0, 0, 1));
    float n101 = dot(hash3f(i + int3(1, 0, 1), seed) * 2.0 - 1.0, f - float3(1, 0, 1));
    float n011 = dot(hash3f(i + int3(0, 1, 1), seed) * 2.0 - 1.0, f - float3(0, 1, 1));
    float n111 = dot(hash3f(i + int3(1, 1, 1), seed) * 2.0 - 1.0, f - float3(1, 1, 1));

    float nx00 = lerp(n000, n100, u.x);
    float nx10 = lerp(n010, n110, u.x);
    float nx01 = lerp(n001, n101, u.x);
    float nx11 = lerp(n011, n111, u.x);
    return lerp(lerp(nx00, nx10, u.y), lerp(nx01, nx11, u.y), u.z);
}

static float sdRoundedBox2D(float2 p, float2 halfExtents, float radius) {
    float2 q = abs(p) - halfExtents + float2(radius, radius);
    return length(max(q, float2(0.0, 0.0))) + min(max(q.x, q.y), 0.0) - radius;
}

struct BrickInternal {
    float  height_m;
    float3 albedo_linear;
    float  roughness;
    float4 semantic_masks;
};

static BrickInternal evalBrickInternal(float3 p_m, BrickParams params) {
    float L = max(params.brick_length_m, 0.05);
    float H = max(params.brick_height_m, 0.02);
    float J = max(params.mortar_joint_m, 0.002);
    float mortar_depth = clamp(params.mortar_depth_m, 0.009, 0.0145);
    float chip_str = saturate(params.edge_chip);

    float pitch_x = L + J;
    float pitch_y = H + J;

    int row = int(floor(p_m.y / pitch_y));
    float stagger = ((row & 1) != 0) ? (0.5 * pitch_x) : 0.0;
    float x_shifted = p_m.x + stagger;
    int col = int(floor(x_shifted / pitch_x));

    float lx = (x_shifted - (float(col) + 0.5) * pitch_x);
    float ly = (p_m.y     - (float(row) + 0.5) * pitch_y);

    int3 brick_id = int3(col, row, 0);
    float3 rndA = hash3f(brick_id, params.seed + 101u);
    float3 rndB = hash3f(brick_id, params.seed + 257u);
    float3 rndC = hash3f(brick_id, params.seed + 419u);

    // 1. Hand-Molded Irregular Edge Wobble & Chipped Kiln Corners
    float edge_wobble = gradNoise3D(p_m * 32.0, params.seed + 313u) * 0.0026
                      + gradNoise3D(p_m * 78.0 + float3(2.1, 9.4, 3.7), params.seed + 349u) * 0.0011;
    float chip_n1 = gradNoise3D(p_m * 52.0 + float3(5.3, 11.7, 2.1), params.seed + 389u);
    float chip_n2 = gradNoise3D(p_m * 115.0 + float3(9.1, 3.4, 7.2), params.seed + 401u);
    float chip_bite = smoothstep(0.14, 0.68, chip_n1 * 0.68 + chip_n2 * 0.32) * 0.0052 * chip_str;

    float2 half_ext = float2(0.5 * L, 0.5 * H);
    float corner_r = 0.0055;
    float sdf = sdRoundedBox2D(float2(lx, ly), half_ext, corner_r) + edge_wobble + chip_bite;

    float bevel_w = 0.0064;
    float brick_mask  = 1.0 - smoothstep(-bevel_w, 0.0010, sdf);
    float mortar_mask = saturate(1.0 - brick_mask);
    float edge_bevel  = saturate(smoothstep(-bevel_w * 1.5, -bevel_w * 0.25, sdf) * (1.0 - smoothstep(-0.0002, 0.0020, sdf)));
    float edge_chip_m = saturate(edge_bevel * (0.38 + 0.62 * smoothstep(0.12, 0.62, chip_n1) * chip_str));

    // 2. Hand-Laid Tilt, Face Offset & Heavy Hand-Molded Clay Surface Grit + Pitting
    float2 tilt = (rndB.xy - 0.5) * 0.020;
    float h_tilt = clamp(tilt.x * lx + tilt.y * ly, -0.0018, 0.0018);
    float h_offset = (rndB.z - 0.5) * 0.0024;

    // Tactile clay ripples, wire-cut drag marks & hand-molded creases
    float clay_macro = gradNoise3D(p_m * 22.0 + rndA * 9.0, params.seed + 443u) * 0.00135
                     + gradNoise3D(float3(p_m.x * 48.0, p_m.y * 16.0, 0.0) + rndC * 5.0, params.seed + 479u) * 0.00075;

    // Dense kiln-fired clay pitting, firing bubbles & granular clay grit (well below 1024px Nyquist!)
    float p1 = gradNoise3D(p_m * 75.0, params.seed + 521u);
    float p2 = gradNoise3D(p_m * 145.0 + float3(3.1, 7.4, 1.9), params.seed + 577u);
    float p3 = gradNoise3D(p_m * 235.0 + float3(8.7, 1.2, 4.3), params.seed + 607u);
    float clay_pits  = smoothstep(0.14, 0.54, p1 * 0.52 + p2 * 0.48);
    float clay_micro = smoothstep(0.10, 0.56, p2 * 0.45 + p3 * 0.55);
    float clay_pore  = saturate(max(clay_pits, clay_micro * 0.78));
    float h_clay_pore = -clay_pits * 0.00185 - clay_micro * 0.00085 + p3 * 0.00045;

    float h_brick = h_offset + h_tilt + clay_macro + h_clay_pore - chip_bite * edge_bevel * 0.75;

    // 3. High-Resolution 2048px Coarse Sandy Lime-Cement Mortar (crisp 1-2mm sand grains, zero aliasing!)
    float trowel_groove = gradNoise3D(float3(p_m.x * 16.0, p_m.y * 58.0, 0.0), params.seed + 641u) * 0.0019;
    float sand_coarse   = gradNoise3D(p_m * 165.0, params.seed + 691u) * 0.00135;
    float sand_fine     = gradNoise3D(p_m * 340.0 + float3(4.2, 6.8, 1.5), params.seed + 719u) * 0.00075;
    float h_mortar = -clamp(mortar_depth - trowel_groove - sand_coarse - sand_fine, 0.0090, 0.0150);

    float bevel_t  = saturate((-sdf) / bevel_w);
    float shoulder = smoothstep(0.0, 1.0, bevel_t);
    float h_total  = clamp(lerp(h_mortar, h_brick, shoulder), -0.0155, 0.0030);

    // 4. Rich Kiln-Fired Clay Albedo (terracotta, burnt clinker, soot, efflorescence, grit)
    float3 clay_red   = float3(0.29, 0.095, 0.055);
    float3 clay_ochre = float3(0.35, 0.165, 0.085);
    float3 clay_clink = float3(0.12, 0.064, 0.048);
    float3 clay_umber = float3(0.21, 0.105, 0.070);

    float3 brick_col = lerp(clay_red, clay_ochre, rndA.x);
    brick_col = lerp(brick_col, clay_umber, rndA.y * 0.65);
    brick_col = lerp(brick_col, clay_clink, smoothstep(0.62, 1.0, rndA.z) * 0.80);

    float kiln_mottle = gradNoise3D(p_m * 16.0 + rndB * 7.0, params.seed + 751u);
    float scorch = smoothstep(0.16, 0.64, gradNoise3D(p_m * 26.0 + rndC * 11.0, params.seed + 773u)) * (0.30 + 0.55 * rndC.x);
    brick_col *= lerp(0.80, 1.18, rndC.y) * (1.0 + kiln_mottle * 0.22 + p3 * 0.09);
    brick_col = lerp(brick_col, float3(0.085, 0.056, 0.046), scorch * 0.62);

    // Chipped edges expose fresher lighter inner clay
    brick_col = lerp(brick_col, brick_col * 1.22 + float3(0.05, 0.024, 0.015), edge_chip_m * 0.58);

    // Crisp darker clay pits & firing pores
    brick_col *= lerp(1.0, 0.62, clay_pits * 0.85);
    brick_col *= lerp(1.0, 0.80, clay_micro * 0.65);

    // Subtle pale lime efflorescence + mortar smear on brick shoulders
    float efflor = smoothstep(0.38, 0.74, gradNoise3D(p_m * 22.0 + float3(6.1, 2.7, 9.4), params.seed + 809u)) * rndC.z * 0.38;
    brick_col = lerp(brick_col, float3(0.45, 0.43, 0.39), efflor);

    // Coarse sandy mortar with crisp 2048px aggregate specks & crevice grime
    float sand_grain = gradNoise3D(p_m * 185.0, params.seed + 821u) * 0.105
                     + gradNoise3D(p_m * 360.0, params.seed + 853u) * 0.075;
    float3 mortar_alb = float3(0.28, 0.265, 0.238) + float3(sand_grain, sand_grain * 0.96, sand_grain * 0.90);
    float crevice_grime = saturate(mortar_mask * (1.0 - smoothstep(0.0, 0.0048, max(sdf, 0.0))));
    mortar_alb *= lerp(1.0, 0.56, crevice_grime * 0.78);

    float smear = edge_bevel * smoothstep(0.06, 0.58, gradNoise3D(p_m * 48.0, params.seed + 877u)) * 0.42;
    brick_col = lerp(brick_col, mortar_alb, smear);

    float3 alb = lerp(mortar_alb, brick_col, brick_mask);
    alb = clamp(alb, float3(0.050, 0.044, 0.040), float3(0.74, 0.72, 0.68));

    // 5. Matte Mineral Roughness [0.76..0.95]
    float r_brick  = lerp(0.77, 0.89, rndB.x) + clay_pore * 0.06 + edge_chip_m * 0.04 + scorch * 0.04;
    float r_mortar = 0.91 + sand_grain * 0.45;
    float r_total  = clamp(lerp(r_mortar, r_brick, brick_mask), 0.76, 0.95);

    BrickInternal res;
    res.height_m = h_total;
    res.albedo_linear = alb;
    res.roughness = r_total;
    res.semantic_masks = float4(brick_mask, mortar_mask, edge_chip_m, clay_pore * brick_mask);
    return res;
}

public float evalBrickHeight(float3 p_m, BrickParams params) {
    return evalBrickInternal(p_m, params).height_m;
}

public BrickSample evalBrick(float3 p_m, BrickParams params) {
    BrickInternal center = evalBrickInternal(p_m, params);
    float eps = max(params.grad_eps_m, 1e-5);
    float inv2eps = 0.5 / eps;
    float3 grad = float3(
        evalBrickHeight(p_m + float3(eps, 0.0, 0.0), params) - evalBrickHeight(p_m - float3(eps, 0.0, 0.0), params),
        evalBrickHeight(p_m + float3(0.0, eps, 0.0), params) - evalBrickHeight(p_m - float3(0.0, eps, 0.0), params),
        evalBrickHeight(p_m + float3(0.0, 0.0, eps), params) - evalBrickHeight(p_m - float3(0.0, 0.0, eps), params)
    ) * inv2eps;

    BrickSample s;
    s.height_m = center.height_m; s.roughness = center.roughness; s.metallic = 0.0; s._pad0 = 0.0;
    s.gradient_xyz_mag = float4(grad, length(grad));
    s.albedo_linear = float4(center.albedo_linear, 1.0);
    s.semantic_masks = center.semantic_masks;
    return s;
}

[shader("compute")]
[numthreads(1, 1, 1)]
public void evalBrickBatch(
    uint3 tid : SV_DispatchThreadID,
    uniform BrickParams params,
    StructuredBuffer<float4> inPositions,
    RWStructuredBuffer<BrickSample> outSamples)
{
    uint idx = tid.x;
    outSamples[idx] = evalBrick(inPositions[idx].xyz, params);
}
