// Aethera Procedural Material Surface Research — Worker E
// Material Morphology: Brick (Metric Fired-Clay Running-Bond Masonry)
//
// Self-contained, deterministic, metric (meters), zero-texture Slang module.
// Targets: Metal (macOS arm64), D3D12/HLSL & SPIR-V (Windows/Vulkan), CPU (C++).
//
// Physical Model:
//   - True ISO/UK metric clay brick dimensions:
//       * Length L = 0.215 m (215 mm)
//       * Height H = 0.065 m (65 mm)
//       * Depth  D = 0.1025 m (102.5 mm)
//       * Mortar joint J = 0.010 m (10 mm), running-bond 0.5-brick course stagger.
//   - Exact 2D rounded-box SDF brick boundaries with rounded & subtly chipped beveled
//     edges.
//   - Deeply recessed mortar joints (-8 mm to -14 mm relative to nominal brick face)
//     with subtle trowel/sand micro-relief.
//   - Per-brick deterministic kiln color, matte roughness, and subtle hand-laid tilt
//     variation.
//   - Fine clay porosity and matte mineral roughness strictly in [0.78..0.94].
//   - ZERO baked lighting, ZERO exaggerated AO, ZERO uncontrolled high-frequency noise.
//
// Algorithm Licenses:
//   - PCG3D integer hash: Jarzynski & Olano (JCGT 2020), MIT / CC0-1.0 compatible.
//   - 3D Quintic Gradient Noise: Perlin (SIGGRAPH 2002), public domain algorithm.
//   - 2D Rounded Box SDF (`sdRoundedBox`): Inigo Quilez, MIT License.
//   - All masonry morphology & physical calibration: original MIT/Apache-2.0.

module brick;

public struct BrickParams {
    public uint  seed;            // Deterministic realization seed
    public float brick_length_m;  // Metric brick length in meters (default 0.215 m = 215 mm)
    public float brick_height_m;  // Metric brick height in meters (default 0.065 m = 65 mm)
    public float brick_depth_m;   // Metric brick depth in meters (default 0.1025 m = 102.5 mm)
    public float mortar_joint_m;  // Metric mortar joint width in meters (default 0.010 m = 10 mm)
    public float mortar_depth_m;  // Nominal mortar recess depth in meters (default 0.011 m = 11 mm, range 8-14 mm)
    public float edge_chip;       // Edge bevel chipping strength [0..1] (default 0.45)
    public float grad_eps_m;      // Finite-difference step in meters for 3D gradient (default 0.00040 m)
};

public struct BrickSample {
    public float  height_m;         // Metric surface height in meters (brick ~0, mortar -0.008..-0.014)
    public float  roughness;        // Perceptual GGX matte mineral roughness [0.78..0.94]
    public float  metallic;         // Strictly 0.0 (dielectric fired clay / lime-cement mortar)
    public float  _pad0;
    public float4 gradient_xyz_mag; // xyz = 3D spatial gradient dh/dp (m/m), w = |grad|
    public float4 albedo_linear;    // rgb = physical linear reflectance [0.04..0.82], a = 1.0
    public float4 semantic_masks;   // x=brick_body, y=mortar_joint, z=edge_bevel_chip, w=clay_pore
};

public BrickParams defaultBrickParams(uint seed) {
    BrickParams p;
    p.seed = seed;
    p.brick_length_m = 0.2150;
    p.brick_height_m = 0.0650;
    p.brick_depth_m  = 0.1025;
    p.mortar_joint_m = 0.0100;
    p.mortar_depth_m = 0.0110;
    p.edge_chip      = 0.45;
    p.grad_eps_m     = 0.00040;
    return p;
}

// --- Deterministic PCG3D Hash (Jarzynski & Olano 2020) ---
static uint3 pcg3d(uint3 v) {
    v = v * 1664525u + 1013904223u;
    v.x += v.y * v.z;
    v.y += v.z * v.x;
    v.z += v.x * v.y;
    v ^= (v >> 16u);
    v.x += v.y * v.z;
    v.y += v.z * v.x;
    v.z += v.x * v.y;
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

// 2D Rounded Box SDF (Inigo Quilez, MIT): returns negative inside box, positive outside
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
    float D = max(params.brick_depth_m,  0.04);
    float J = max(params.mortar_joint_m, 0.002);
    float mortar_depth = clamp(params.mortar_depth_m, 0.008, 0.014);
    float chip_str = saturate(params.edge_chip);

    // Coordinating metric pitches (length + mortar, height + mortar, depth + mortar)
    float pitch_x = L + J;
    float pitch_y = H + J;
    float pitch_z = D + J;

    // Running-bond course index and 0.5-brick stagger on odd rows
    int row = int(floor(p_m.y / pitch_y));
    int depth_idx = int(floor(p_m.z / pitch_z));
    float stagger = ((row & 1) != 0) ? (0.5 * pitch_x) : 0.0;

    float x_shifted = p_m.x + stagger;
    int col = int(floor(x_shifted / pitch_x));

    // Local coordinates centered on brick cell in meters:
    // lx in [-pitch_x/2, +pitch_x/2], ly in [-pitch_y/2, +pitch_y/2]
    float lx = (x_shifted - (float(col) + 0.5) * pitch_x);
    float ly = (p_m.y     - (float(row) + 0.5) * pitch_y);

    // Deterministic per-brick random attributes
    int3 brick_id = int3(col, row, depth_idx);
    float3 rndA = hash3f(brick_id, params.seed + 101u);
    float3 rndB = hash3f(brick_id, params.seed + 257u);

    // Subtle organic edge wobble & localized chipping (strictly band-limited)
    float edge_wobble = gradNoise3D(p_m * 38.0, params.seed + 313u) * 0.0014;
    float chip_noise  = gradNoise3D(p_m * 62.0 + float3(5.3, 11.7, 2.1), params.seed + 389u);
    float chip_bite   = smoothstep(0.30, 0.78, chip_noise) * 0.0028 * chip_str;

    // Exact metric half-extents of the clay brick body (excluding mortar joint)
    float2 half_ext = float2(0.5 * L, 0.5 * H);
    float corner_r = 0.0045; // 4.5 mm rounded kiln corner

    // Signed distance to brick boundary in meters (<0 inside brick, >0 in mortar)
    float sdf = sdRoundedBox2D(float2(lx, ly), half_ext, corner_r) + edge_wobble + chip_bite;

    // Smooth bevel transition zone at the brick perimeter (~5.5 mm bevel width)
    float bevel_w = 0.0055;
    // brick_mask = 1 deep inside brick, 0 in mortar joint
    float brick_mask = 1.0 - smoothstep(-bevel_w, 0.0008, sdf);
    float mortar_mask = saturate(1.0 - brick_mask);

    // Edge bevel & chip semantic mask peaks right along the beveled rim
    float edge_bevel_mask = saturate(smoothstep(-bevel_w * 1.4, -bevel_w * 0.35, sdf) * (1.0 - smoothstep(-0.0002, 0.0018, sdf)));
    float edge_chip_mask = saturate(edge_bevel_mask * (0.45 + 0.55 * smoothstep(0.25, 0.70, chip_noise) * chip_str));

    // --- Per-Brick Hand-Laid Tilt & Face Offset (in meters) ---
    // Tilt up to +-0.009 m/m (~0.5 deg) and face offset +-0.8 mm
    float2 tilt = (rndB.xy - 0.5) * 0.014;
    float h_tilt = clamp(tilt.x * lx + tilt.y * ly, -0.0012, 0.0012);
    float h_offset = (rndB.z - 0.5) * 0.0016;

    // Subtle kiln-warped clay face undulation (~0.45 mm)
    float clay_macro = gradNoise3D(p_m * 16.0 + rndA * 9.0, params.seed + 443u) * 0.00045;

    // Fine clay porosity (band-limited two-scale mineral micro-pits, -0.15 to -0.55 mm)
    float pore_n1 = gradNoise3D(p_m * 115.0, params.seed + 521u);
    float pore_n2 = gradNoise3D(p_m * 210.0 + float3(3.1, 7.4, 1.9), params.seed + 577u);
    float clay_pore = smoothstep(0.26, 0.72, pore_n1 * 0.65 + pore_n2 * 0.35);
    float h_clay_pore = -clay_pore * 0.00042;

    // Brick face height (nominal ~ 0.0 m, beveled down smoothly toward mortar)
    float h_brick = h_offset + h_tilt + clay_macro + h_clay_pore - chip_bite * edge_bevel_mask * 0.55;

    // --- Deeply Recessed Mortar Height (-8 mm to -14 mm) ---
    // Subtle trowel & aggregate sand undulation within +-1.8 mm around nominal mortar_depth
    float mortar_undul = gradNoise3D(p_m * 28.0, params.seed + 641u) * 0.0014
                       + gradNoise3D(p_m * 140.0, params.seed + 691u) * 0.00035;
    float h_mortar = -clamp(mortar_depth - mortar_undul, 0.0080, 0.0140);

    // Smooth curved bevel profile connecting brick face to deeply recessed mortar
    float bevel_t = saturate((-sdf) / bevel_w);
    // Quarter-circle-like rounded shoulder (sqrt/smoothstep blend)
    float shoulder = smoothstep(0.0, 1.0, bevel_t);
    float h_total = lerp(h_mortar, h_brick, shoulder);

    // --- Physical Linear Albedo (calibrated [0.04..0.82], ZERO baked lighting/AO) ---
    // Kiln-fired clay palette: terracotta, burnt sienna, ochre-clay, muted plum-brown
    float3 clay_terracotta = float3(0.31, 0.125, 0.075);
    float3 clay_ochre      = float3(0.36, 0.185, 0.105);
    float3 clay_plum       = float3(0.18, 0.095, 0.078);

    float3 brick_base = lerp(clay_terracotta, clay_ochre, rndA.x);
    brick_base = lerp(brick_base, clay_plum, smoothstep(0.55, 1.0, rndA.y) * 0.65);

    // Per-brick brightness & subtle kiln-flash mottling across the brick face
    float kiln_flash = gradNoise3D(p_m * 12.0 + rndB * 5.0, params.seed + 751u) * 0.12;
    brick_base *= lerp(0.84, 1.14, rndA.z) * (1.0 + kiln_flash);

    // Chipped edges reveal slightly fresher lighter inner fired clay
    float3 inner_clay = brick_base * 1.12 + float3(0.03, 0.018, 0.012);
    brick_base = lerp(brick_base, inner_clay, edge_chip_mask * 0.45);

    // Fine clay pores subtly shift clay reflectance (never pitch black!)
    brick_base *= lerp(1.0, 0.88, clay_pore * 0.65);

    // Lime-cement sand mortar: pale warm mineral gray [0.27..0.41]
    float mortar_sand = gradNoise3D(p_m * 95.0, params.seed + 821u) * 0.045;
    float3 mortar_alb = float3(0.35, 0.335, 0.305) + float3(mortar_sand, mortar_sand * 0.96, mortar_sand * 0.90);

    float3 alb = lerp(mortar_alb, brick_base, brick_mask);
    alb = clamp(alb, float3(0.06, 0.05, 0.045), float3(0.76, 0.74, 0.70));

    // --- Matte Mineral Roughness strictly in [0.78..0.94] ---
    float r_brick = lerp(0.79, 0.89, rndB.x) + clay_pore * 0.04 + edge_chip_mask * 0.03;
    float r_mortar = 0.89 + mortar_sand * 0.5;
    float r_total = clamp(lerp(r_mortar, r_brick, brick_mask), 0.78, 0.94);

    BrickInternal res;
    res.height_m = h_total;
    res.albedo_linear = alb;
    res.roughness = r_total;
    res.semantic_masks = float4(brick_mask, mortar_mask, edge_chip_mask, clay_pore * brick_mask);
    return res;
}

public float evalBrickHeight(float3 p_m, BrickParams params) {
    return evalBrickInternal(p_m, params).height_m;
}

public BrickSample evalBrick(float3 p_m, BrickParams params) {
    BrickInternal center = evalBrickInternal(p_m, params);

    float eps = max(params.grad_eps_m, 1e-5);
    float inv2eps = 0.5 / eps;
    float hx_p = evalBrickHeight(p_m + float3(eps, 0.0, 0.0), params);
    float hx_m = evalBrickHeight(p_m - float3(eps, 0.0, 0.0), params);
    float hy_p = evalBrickHeight(p_m + float3(0.0, eps, 0.0), params);
    float hy_m = evalBrickHeight(p_m - float3(0.0, eps, 0.0), params);
    float hz_p = evalBrickHeight(p_m + float3(0.0, 0.0, eps), params);
    float hz_m = evalBrickHeight(p_m - float3(0.0, 0.0, eps), params);

    float3 grad = float3(hx_p - hx_m, hy_p - hy_m, hz_p - hz_m) * inv2eps;

    BrickSample s;
    s.height_m = center.height_m;
    s.roughness = center.roughness;
    s.metallic = 0.0;
    s._pad0 = 0.0;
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
