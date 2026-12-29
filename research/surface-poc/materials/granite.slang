// Aethera Procedural Material Surface Research — Worker E
// Material Morphology: Granite (Plutonic Igneous Rock)
//
// Self-contained, deterministic, metric (meters), zero-texture Slang module.
// Targets: Metal (macOS arm64), D3D12/HLSL & SPIR-V (Windows/Vulkan), CPU (C++).
//
// Physical Model:
//   - Interlocking 3-phase mineral crystal tessellation (3D Worley/Voronoi):
//       * Quartz (~32%): hard smoky-gray silica, proud micro-relief, sharper cleavage.
//       * Feldspar (~50%): warm cream/pinkish-buff alkali crystals, medium roughness.
//       * Biotite (~18%): dark mica flakes (linear albedo >= 0.055), recessed & flaky.
//   - Controlled macro/meso cleavage fractures and weathered mineral pull-out cavities.
//   - Optional `polish` [0..1] parameter (0.0 default = rough unpolished cleft granite;
//     1.0 = honed/polished slab where crystal relief flattens and roughness drops while
//     deep pits remain rough).
//   - ZERO baked lighting, ZERO fake AO, ZERO uncontrolled high-frequency noise.
//
// Algorithm Licenses:
//   - PCG3D integer hash: Jarzynski & Olano (JCGT 2020), MIT / CC0-1.0 compatible.
//   - 3D Quintic Gradient Noise: Perlin (SIGGRAPH 2002), public domain algorithm.
//   - 3D Cellular (Worley) Noise: Worley (SIGGRAPH 1996), public domain algorithm.
//   - All morphology composition & physical calibration: original MIT/Apache-2.0.

module granite;

public struct GraniteParams {
    public uint  seed;               // Deterministic realization seed
    public float grain_scale_m;      // Nominal mineral grain diameter in meters (default 0.006 m = 6 mm)
    public float fracture_scale_m;   // Macro cleavage fracture spacing in meters (default 0.16 m)
    public float fracture_strength;  // Fracture & cavity intensity [0..1] (default 0.55)
    public float polish;             // Surface polish [0..1] (default 0.0 = rough unpolished)
    public float warmth;             // Feldspar warm-pink vs cool-gray balance [0..1] (default 0.45)
    public float grad_eps_m;         // Finite-difference step in meters for 3D gradient (default 0.00035 m)
    public float _pad0;
};

public struct GraniteSample {
    public float  height_m;          // Metric surface height in meters
    public float  roughness;         // Perceptual GGX roughness [0.06..0.95]
    public float  metallic;          // Strictly 0.0 (dielectric silicate rock)
    public float  _pad0;
    public float4 gradient_xyz_mag;  // xyz = 3D spatial gradient dh/dp (m/m), w = |grad|
    public float4 albedo_linear;     // rgb = physical linear reflectance [0.04..0.82], a = 1.0
    public float4 semantic_masks;    // x=quartz, y=feldspar, z=biotite, w=fracture_cavity
};

public GraniteParams defaultGraniteParams(uint seed) {
    GraniteParams p;
    p.seed = seed;
    p.grain_scale_m = 0.0060;
    p.fracture_scale_m = 0.1600;
    p.fracture_strength = 0.55;
    p.polish = 0.0;
    p.warmth = 0.45;
    p.grad_eps_m = 0.00035;
    p._pad0 = 0.0;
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

static uint3 hashCell3(int3 cell, uint seed) {
    uint3 u = uint3(asuint(cell.x), asuint(cell.y), asuint(cell.z));
    u ^= uint3(seed * 0x9E3779B9u, seed * 0x85EBCA6Bu, seed * 0xC2B2AE35u);
    return pcg3d(u);
}

static float3 hash3f(int3 cell, uint seed) {
    uint3 h = hashCell3(cell, seed);
    return float3(h) * (1.0 / 4294967296.0);
}

static float3 quintic(float3 t) {
    return t * t * t * (t * (t * 6.0 - 15.0) + 10.0);
}

// Band-limited 3D gradient noise in [-1, 1]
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

    float nxy0 = lerp(nx00, nx10, u.y);
    float nxy1 = lerp(nx01, nx11, u.y);
    return lerp(nxy0, nxy1, u.z);
}

struct Voronoi3DResult {
    float  f1;
    float  f2;
    float  edge_dist;   // f2 - f1 (0 at crystal seam)
    float3 cell_rand;   // deterministic [0,1)^3 per nearest crystal
    float3 delta_vec;   // vector from crystal center to sample point
};

// 3D Worley cellular tessellation for interlocking mineral grains
static Voronoi3DResult voronoi3D(float3 p, uint seed, float jitter) {
    int3 baseCell = int3(floor(p));
    float3 fracPos = frac(p);

    float d1 = 1e9;
    float d2 = 1e9;
    float3 bestRand = float3(0.0, 0.0, 0.0);
    float3 bestDelta = float3(0.0, 0.0, 0.0);

    for (int z = -1; z <= 1; ++z) {
        for (int y = -1; y <= 1; ++y) {
            for (int x = -1; x <= 1; ++x) {
                int3 offset = int3(x, y, z);
                int3 cell = baseCell + offset;
                float3 rnd = hash3f(cell, seed);
                float3 featurePt = float3(offset) + lerp(float3(0.5, 0.5, 0.5), rnd, jitter);
                float3 diff = fracPos - featurePt;
                float distSq = dot(diff, diff);

                if (distSq < d1) {
                    d2 = d1;
                    d1 = distSq;
                    bestRand = rnd;
                    bestDelta = diff;
                } else if (distSq < d2) {
                    d2 = distSq;
                }
            }
        }
    }

    Voronoi3DResult r;
    r.f1 = sqrt(d1);
    r.f2 = sqrt(d2);
    r.edge_dist = r.f2 - r.f1;
    r.cell_rand = bestRand;
    r.delta_vec = bestDelta;
    return r;
}

struct GraniteInternal {
    float  height_m;
    float3 albedo_linear;
    float  roughness;
    float4 semantic_masks;
};

static GraniteInternal evalGraniteInternal(float3 p_m, GraniteParams params) {
    float grain_scale = max(params.grain_scale_m, 0.001);
    float frac_scale = max(params.fracture_scale_m, 0.02);
    float polish = saturate(params.polish);
    float frac_str = saturate(params.fracture_strength);
    float warmth = saturate(params.warmth);

    // Subtle low-frequency domain warp so crystal boundaries interlock organically
    float3 warp = float3(
        gradNoise3D(p_m * (0.45 / grain_scale), params.seed + 11u),
        gradNoise3D(p_m * (0.45 / grain_scale) + float3(13.7, 5.1, 2.9), params.seed + 23u),
        gradNoise3D(p_m * (0.45 / grain_scale) + float3(4.3, 19.2, 8.4), params.seed + 37u)
    );
    float3 p_grain = p_m / grain_scale + warp * 0.22;

    Voronoi3DResult crystal = voronoi3D(p_grain, params.seed + 101u, 0.88);
    // Secondary finer sub-grain crystal modulation for internal cleavage facets
    float sub_facet = gradNoise3D(p_grain * 1.65 + crystal.cell_rand * 7.0, params.seed + 211u);

    // Smooth mineral phase classification based on deterministic crystal hash
    // Thresholds: Quartz [0.00..0.32), Feldspar [0.32..0.82), Biotite [0.82..1.00]
    float phase_u = crystal.cell_rand.x;
    float w_quartz   = 1.0 - smoothstep(0.30, 0.34, phase_u);
    float w_biotite  = smoothstep(0.80, 0.84, phase_u);
    float w_feldspar = saturate(1.0 - w_quartz - w_biotite);
    float w_sum = max(w_quartz + w_feldspar + w_biotite, 1e-5);
    w_quartz   /= w_sum;
    w_feldspar /= w_sum;
    w_biotite  /= w_sum;

    // Inter-crystal seam groove (narrow recessed boundary between interlocking crystals)
    float seam_mask = 1.0 - smoothstep(0.0, 0.14, crystal.edge_dist);

    // Crystal orientation tilt for realistic flat cleavage facets
    float3 crystal_dir = normalize(crystal.cell_rand * 2.0 - 1.0 + float3(1e-4, 1e-4, 1e-4));
    float cleavage_plane = clamp(dot(crystal.delta_vec, crystal_dir), -0.6, 0.6);

    // --- Per-phase metric micro-height (unpolished, in meters) ---
    // Quartz (Mohs 7): prouder (+0.30..+0.75 mm), conchoidal curvature
    float h_quartz = (0.00045 + 0.00025 * crystal.cell_rand.y + 0.00018 * sub_facet);
    // Feldspar (Mohs 6): flat cleavage step (0.0..+0.30 mm)
    float h_feldspar = (0.00012 + 0.00022 * cleavage_plane + 0.00010 * crystal.cell_rand.z);
    // Biotite (Mohs 2.5-3): recessed weathered mica flake (-0.48..-0.12 mm)
    float h_biotite = (-0.00032 - 0.00018 * crystal.cell_rand.y + 0.00008 * cleavage_plane);

    float h_mineral = w_quartz * h_quartz + w_feldspar * h_feldspar + w_biotite * h_biotite;
    h_mineral -= seam_mask * 0.00028;

    // --- Controlled Macro/Meso Cleavage Fractures ---
    float3 p_frac_warp = float3(
        gradNoise3D(p_m * (2.2 / frac_scale), params.seed + 307u),
        gradNoise3D(p_m * (2.2 / frac_scale) + float3(9.1, 3.7, 14.2), params.seed + 313u),
        gradNoise3D(p_m * (2.2 / frac_scale) + float3(2.4, 11.8, 6.5), params.seed + 331u)
    );
    Voronoi3DResult macro_frac = voronoi3D(p_m / frac_scale + p_frac_warp * 0.32, params.seed + 401u, 0.90);
    // Sparse spatial gate so fractures occur in natural zones rather than everywhere
    float frac_zone = smoothstep(0.10, 0.55, gradNoise3D(p_m * (0.85 / frac_scale), params.seed + 419u) * 0.5 + 0.5);
    float crack_profile = (1.0 - smoothstep(0.0, 0.065, macro_frac.edge_dist)) * frac_zone * frac_str;

    // --- Controlled Meso/Micro Weathering Cavities (biotite/grain pull-out pits) ---
    Voronoi3DResult cavity_cell = voronoi3D(p_m / (grain_scale * 4.5), params.seed + 503u, 0.85);
    float cavity_gate = smoothstep(0.76, 0.92, cavity_cell.cell_rand.x);
    float cavity_profile = (1.0 - smoothstep(0.08, 0.36, cavity_cell.f1)) * cavity_gate * frac_str;

    float fracture_cavity_mask = saturate(max(crack_profile, cavity_profile));

    // Macro surface undulation (gentle split-rock cleft geometry, ~1.2 mm)
    float h_macro = gradNoise3D(p_m * (1.2 / frac_scale), params.seed + 601u) * 0.00110;

    // Polish attenuates mineral relief and macro cleft strongly, but leaves residual deep pits
    float relief_atten = lerp(1.0, 0.08, polish);
    float pit_atten = lerp(1.0, 0.28, polish);

    float h_total = (h_macro + h_mineral) * relief_atten
                  - (crack_profile * 0.0024 + cavity_profile * 0.0014) * pit_atten;

    // --- Physical Linear Albedo (calibrated [0.04..0.82], ZERO baked lighting/AO) ---
    // Quartz: neutral-cool smoky translucent gray [0.40..0.56]
    float q_tone = lerp(0.42, 0.55, crystal.cell_rand.y);
    float3 alb_quartz = float3(q_tone * 0.98, q_tone * 0.99, q_tone * 1.02)
                      + float3(0.02, 0.02, 0.02) * sub_facet;

    // Feldspar: warm cream-buff to muted rose-orthoclase depending on `warmth` [0.30..0.50]
    float f_tone = lerp(0.32, 0.48, crystal.cell_rand.z);
    float3 alb_feldspar_cool = float3(f_tone * 1.02, f_tone * 0.99, f_tone * 0.95);
    float3 alb_feldspar_warm = float3(f_tone * 1.16, f_tone * 0.94, f_tone * 0.82);
    float3 alb_feldspar = lerp(alb_feldspar_cool, alb_feldspar_warm, warmth);

    // Biotite: dark iron-magnesium mica [0.055..0.11] (strictly >= 0.04)
    float b_tone = lerp(0.058, 0.105, crystal.cell_rand.y);
    float3 alb_biotite = float3(b_tone * 0.96, b_tone * 0.98, b_tone * 1.04);

    float3 alb = w_quartz * alb_quartz + w_feldspar * alb_feldspar + w_biotite * alb_biotite;

    // Fractures expose slightly dustier crushed silicate mineral (NOT fake black AO)
    float3 alb_dust = float3(0.24, 0.23, 0.22);
    alb = lerp(alb, alb_dust, fracture_cavity_mask * 0.35);

    // Polished stone exhibits slight wet-index deepening (~12%) due to reduced micro-scatter
    alb *= lerp(1.0, 0.88, polish);
    alb = clamp(alb, float3(0.045, 0.045, 0.045), float3(0.78, 0.78, 0.78));

    // --- Physical Roughness per Mineral Phase & Polish ---
    float r_quartz_unpol   = lerp(0.38, 0.50, crystal.cell_rand.z);
    float r_feldspar_unpol = lerp(0.54, 0.68, crystal.cell_rand.y);
    float r_biotite_unpol  = lerp(0.32, 0.44, crystal.cell_rand.z);

    float r_quartz_pol   = 0.075;
    float r_feldspar_pol = 0.115;
    float r_biotite_pol  = 0.175;

    float r_mineral = w_quartz   * lerp(r_quartz_unpol, r_quartz_pol, polish)
                    + w_feldspar * lerp(r_feldspar_unpol, r_feldspar_pol, polish)
                    + w_biotite  * lerp(r_biotite_unpol, r_biotite_pol, polish);

    // Seams and cleavage cavities remain rough even when the face is polished
    float r_total = lerp(r_mineral, 0.86, saturate(fracture_cavity_mask * 0.85 + seam_mask * (0.25 * (1.0 - 0.5 * polish))));
    r_total = clamp(r_total, 0.06, 0.95);

    GraniteInternal res;
    res.height_m = h_total;
    res.albedo_linear = alb;
    res.roughness = r_total;
    res.semantic_masks = float4(w_quartz, w_feldspar, w_biotite, fracture_cavity_mask);
    return res;
}

public float evalGraniteHeight(float3 p_m, GraniteParams params) {
    return evalGraniteInternal(p_m, params).height_m;
}

public GraniteSample evalGranite(float3 p_m, GraniteParams params) {
    GraniteInternal center = evalGraniteInternal(p_m, params);

    // Central finite-difference 3D spatial gradient dh/dp (m/m)
    float eps = max(params.grad_eps_m, 1e-5);
    float inv2eps = 0.5 / eps;
    float hx_p = evalGraniteHeight(p_m + float3(eps, 0.0, 0.0), params);
    float hx_m = evalGraniteHeight(p_m - float3(eps, 0.0, 0.0), params);
    float hy_p = evalGraniteHeight(p_m + float3(0.0, eps, 0.0), params);
    float hy_m = evalGraniteHeight(p_m - float3(0.0, eps, 0.0), params);
    float hz_p = evalGraniteHeight(p_m + float3(0.0, 0.0, eps), params);
    float hz_m = evalGraniteHeight(p_m - float3(0.0, 0.0, eps), params);

    float3 grad = float3(hx_p - hx_m, hy_p - hy_m, hz_p - hz_m) * inv2eps;

    GraniteSample s;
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
public void evalGraniteBatch(
    uint3 tid : SV_DispatchThreadID,
    uniform GraniteParams params,
    StructuredBuffer<float4> inPositions,
    RWStructuredBuffer<GraniteSample> outSamples)
{
    uint idx = tid.x;
    outSamples[idx] = evalGranite(inPositions[idx].xyz, params);
}
