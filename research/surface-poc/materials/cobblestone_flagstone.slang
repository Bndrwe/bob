// Aethera Procedural Material Surface Research — Medieval Cobblestone & Irregular Flagstone (Iter 7)
// Hand-Laid Worn Medieval Stone Paving (2048px @ 0.44mm/texel, F_v2 GPU-Baked Cache):
//   - Macro: irregular hand-fitted medieval flagstones & cobblestones via rotated, warped
//     power-weighted Laguerre partition (ZERO square grid, ZERO Voronoi honeycomb, ZERO
//     periodic FFT tiling!) with variable 8-22 mm recessed compacted-dirt joints.
//   - Meso: razor-crisp stone-to-dirt contact rim with smooth-banked height profile (ZERO POM
//     stair-step striping!), bold 3-plane quarried rock cleavage, localized angular edge chips,
//     individual stone settlement (-12 mm joints to +4 mm crowns) & strong 2D tilt, and rare cracks.
//   - Micro (2048px): domain-warped 1.7 mm interlocking crystalline mineral grain + sedimentary
//     veining (basalt, speckled granite, warm porphyry, ochre sandstone, aged limestone) with
//     traffic-burnished crowns (roughness 0.58-0.74) vs matte crumbly dry dirt joints (0.88-0.96).
// License: MIT / Apache-2.0. Zero external textures.

module cobblestone_flagstone;

public struct CobblestoneParams {
    public uint  seed;
    public float stone_scale_m;
    public float joint_width_m;
    public float joint_depth_m;
    public float wear_polish;
    public float edge_chip;
    public float warmth;
    public float grad_eps_m;
};

public struct CobblestoneSample {
    public float  height_m;
    public float  roughness;
    public float  metallic;
    public float  _pad0;
    public float4 gradient_xyz_mag;
    public float4 albedo_linear;
    public float4 semantic_masks; // x=stone, y=joint, z=edge_chip, w=cavity
};

public CobblestoneParams defaultCobblestoneParams(uint seed) {
    CobblestoneParams p;
    p.seed = seed; p.stone_scale_m = 0.100; p.joint_width_m = 0.0130;
    p.joint_depth_m = 0.0110; p.wear_polish = 0.68; p.edge_chip = 0.88;
    p.warmth = 0.64; p.grad_eps_m = 0.00028;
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

    float nx00 = lerp(n000, n100, u.x); float nx10 = lerp(n010, n110, u.x);
    float nx01 = lerp(n001, n101, u.x); float nx11 = lerp(n011, n111, u.x);
    return lerp(lerp(nx00, nx10, u.y), lerp(nx01, nx11, u.y), u.z);
}

static float fbm3(float3 p, uint seed) {
    float v = 0.0, amp = 0.5;
    for (int i = 0; i < 3; ++i) {
        v += amp * gradNoise3D(p, seed + uint(i) * 37u);
        p = p * 2.07 + float3(11.3, 7.1, 5.7);
        amp *= 0.5;
    }
    return v;
}

static float ridgedFbm3(float3 p, uint seed) {
    float sum = 0.0, amp = 0.56, w = 1.0;
    for (int i = 0; i < 3; ++i) {
        float n = clamp(1.0 - abs(gradNoise3D(p, seed + uint(i) * 53u) * 1.62), 0.0, 1.0);
        n = n * n * w;
        w = clamp(n * 1.80, 0.14, 1.0);
        sum += n * amp;
        p = p * 2.11 + float3(5.9, 13.7, 3.3);
        amp *= 0.48;
    }
    return sum;
}

static float sminPoly(float a, float b, float k) {
    float h = saturate(0.5 + 0.5 * (b - a) / max(k, 1e-5));
    return lerp(b, a, h) - k * h * (1.0 - h);
}

static float2 rot2(float2 v, float a) {
    float s = sin(a), c = cos(a);
    return float2(c * v.x - s * v.y, s * v.x + c * v.y);
}

// Organic domain-warped 1.7 mm interlocking mineral crystal grain (ZERO terrazzo polygon look!)
static float3 evalMineralCrystal(float3 p_m, float crystal_m, uint seed) {
    float2 warp = float2(
        gradNoise3D(p_m * 320.0, seed + 13u),
        gradNoise3D(p_m * 320.0 + float3(4.7, 8.3, 2.1), seed + 29u)
    ) * (crystal_m * 0.42);
    float2 q = (p_m.xy + warp + float2(p_m.z * 0.71, -p_m.z * 0.57)) / crystal_m;
    int2 base = int2(floor(q));
    float2 fq = frac(q);
    float d1 = 1e9, d2 = 1e9;
    float3 best_r = float3(0.5, 0.5, 0.5);
    for (int dy = -1; dy <= 1; ++dy) {
        for (int dx = -1; dx <= 1; ++dx) {
            int2 c = base + int2(dx, dy);
            float3 r = hash3f(int3(c.x, c.y, 19), seed);
            float2 diff = fq - (float2(dx, dy) + lerp(float2(0.12, 0.12), float2(0.88, 0.88), r.xy));
            float d = dot(diff, diff);
            if (d < d1) { d2 = d1; d1 = d; best_r = r; }
            else if (d < d2) { d2 = d; }
        }
    }
    return float3(best_r.x, best_r.z, saturate((sqrt(d2) - sqrt(d1)) * 2.4));
}

struct StoneCell {
    float  edge_dist_m;
    float2 local_m;
    float3 rndA;
    float3 rndB;
    float3 rndC;
};

static StoneCell evalIrregularFlagstone(float3 p_m, float scale_m, uint seed) {
    float w_col = scale_m * 1.28;
    float h_row = scale_m * 0.86;

    float2 p_xy = rot2(p_m.xy + float2(p_m.z * 0.61, -p_m.z * 0.47), 0.31);
    p_xy += float2(
        fbm3(p_m * 1.85 + float3(2.3, 8.1, 4.7), seed + 17u) * 0.030,
        fbm3(p_m * 1.85 + float3(9.7, 1.4, 6.2), seed + 31u) * 0.028
    );

    float2 q = float2(p_xy.x / w_col, p_xy.y / h_row);
    int2 base = int2(floor(q));
    float2 fq = frac(q);

    float2 diffs_m[9]; float weights[9];
    float3 rAs[9]; float3 rBs[9]; float3 rCs[9];
    int best_idx = 0, idx = 0;
    float best_score = 1e9;

    for (int dy = -1; dy <= 1; ++dy) {
        int cy = base.y + dy;
        float r_ph = hash3f(int3(0, cy, 7), seed + 59u).x;
        float stag = (((cy & 1) != 0) ? 0.50 : 0.0) + (r_ph - 0.5) * 0.52;
        for (int dx = -1; dx <= 1; ++dx) {
            int cx = base.x + dx;
            int3 cid = int3(cx, cy, 11);
            float3 rA = hash3f(cid, seed + 101u);
            float3 rB = hash3f(cid, seed + 257u);
            float3 rC = hash3f(cid, seed + 419u);

            float2 pt = float2(float(dx) + stag + lerp(0.14, 0.86, rA.x),
                               float(dy) + lerp(0.18, 0.82, rA.y));
            float2 d_m = (pt - fq) * float2(w_col, h_row);
            float power_w = (rA.z - 0.5) * (scale_m * scale_m * 0.24);
            float score = dot(d_m, d_m) - power_w;
            diffs_m[idx] = d_m; weights[idx] = power_w;
            rAs[idx] = rA; rBs[idx] = rB; rCs[idx] = rC;
            if (score < best_score) { best_score = score; best_idx = idx; }
            idx += 1;
        }
    }

    float2 best_d = diffs_m[best_idx];
    float best_w = weights[best_idx], min_edge_m = 1e9;
    float corner_round_m = scale_m * lerp(0.058, 0.088, rCs[best_idx].z);
    for (int k = 0; k < 9; ++k) {
        if (k == best_idx) continue;
        float2 ab = diffs_m[k] - best_d;
        float d_edge = (dot(0.5 * (best_d + diffs_m[k]), ab) + 0.5 * (best_w - weights[k])) / max(length(ab), 1e-5);
        min_edge_m = (min_edge_m > 1e8) ? d_edge : sminPoly(min_edge_m, d_edge, corner_round_m);
    }

    StoneCell sc;
    sc.edge_dist_m = max(min_edge_m, 0.0); sc.local_m = -best_d;
    sc.rndA = rAs[best_idx]; sc.rndB = rBs[best_idx]; sc.rndC = rCs[best_idx];
    return sc;
}

struct CobblestoneInternal {
    float  height_m;
    float3 albedo_linear;
    float  roughness;
    float4 semantic_masks;
};

static CobblestoneInternal evalCobblestoneInternal(float3 p_m, CobblestoneParams params) {
    float scale_m = clamp(params.stone_scale_m, 0.070, 0.30);
    float j_base  = clamp(params.joint_width_m, 0.008, 0.022);
    float j_depth = clamp(params.joint_depth_m, 0.007, 0.012);
    float polish  = saturate(params.wear_polish);
    float chip_s  = saturate(params.edge_chip);
    float warmth  = saturate(params.warmth);

    StoneCell sc = evalIrregularFlagstone(p_m, scale_m, params.seed);

    // 1. VARIABLE JOINT WIDTH (8-22 mm) + HAND-DRESSED EDGES + LOCALIZED SPALL CHIPS
    float j_var = saturate(0.50 + fbm3(p_m * 3.3 + float3(4.1, 7.3, 2.2), params.seed + 503u) * 0.92
                         + (sc.rndB.z - 0.5) * 0.42);
    float half_joint_m = clamp(j_base * lerp(0.56, 1.48, j_var) * 0.5, 0.0040, 0.0110);

    float edge_wobble = gradNoise3D(p_m * 20.0, params.seed + 541u) * 0.0022
                      + gradNoise3D(p_m * 52.0 + float3(3.7, 9.1, 1.5), params.seed + 577u) * 0.0007;
    float chip_patch = smoothstep(0.12, 0.56, gradNoise3D(p_m * 20.0 + sc.rndA * 9.0, params.seed + 601u));
    float chip_shape = smoothstep(0.16, 0.66, gradNoise3D(p_m * 54.0 + sc.rndB * 7.0, params.seed + 631u));
    float chip_raw   = chip_patch * chip_shape;
    float chip_bite  = chip_raw * 0.0056 * chip_s;

    float stone_sdf = (sc.edge_dist_m - half_joint_m) - edge_wobble - chip_bite;

    // RAZOR-CRISP 2.2mm visual rock rim + organically varied worn bevel (NO uniform CAD chamfer!)
    float bevel_var  = saturate(0.5 + fbm3(p_m * 18.0 + sc.rndB * 5.0, params.seed + 653u) * 0.95);
    float bevel_w    = lerp(0.0085, 0.0155, bevel_var);
    float stone_mask = smoothstep(-0.0006, 0.0016, stone_sdf);
    float joint_mask = saturate(1.0 - stone_mask);
    float crown_mask = smoothstep(bevel_w * 0.25, bevel_w * 1.15, stone_sdf);
    float edge_zone  = saturate(smoothstep(-0.0010, bevel_w * 0.30, stone_sdf)
                              * (1.0 - smoothstep(bevel_w * 0.45, bevel_w * 1.35, stone_sdf)));
    float edge_chip_mask = saturate(edge_zone * (0.28 + 0.72 * chip_raw * chip_s));

    // 2. BOLD QUARRIED ROCK CLEAVAGE, STRONG PER-STONE TILT & ORGANIC MINERAL CRYSTALS
    float3 p_stone = p_m + sc.rndC * 4.3;
    float h_stone_off = (sc.rndB.z - 0.46) * 0.0046;
    float2 tilt_slope = (sc.rndB.xy - 0.5) * 0.044;
    float h_tilt      = clamp(dot(sc.local_m, tilt_slope), -0.0024, 0.0024);
    float h_dome      = smoothstep(0.0, 1.0, saturate(stone_sdf / (bevel_w * 2.0))) * 0.00125;

    // Bold 3-plane fractured quarry rock cleavage (organic smooth-min, ZERO sharp CAD crease)
    float2 nloc = sc.local_m / max(scale_m * 0.55, 0.03);
    float a0 = sc.rndA.z * 6.2831;
    float f1 = 0.0026 - dot(nloc, float2(cos(a0),        sin(a0)))        * 0.0021;
    float f2 = 0.0024 - dot(nloc, float2(cos(a0 + 2.15), sin(a0 + 2.15))) * 0.0019;
    float f3 = 0.0025 - dot(nloc, float2(cos(a0 + 4.30), sin(a0 + 4.30))) * 0.0018;
    float h_facet = sminPoly(sminPoly(f1, f2, 0.0011), f3, 0.0011) - 0.0014;

    float rock_ledge = (ridgedFbm3(p_stone * 22.0, params.seed + 701u) - 0.45) * 0.00265;
    float rock_spall = (ridgedFbm3(p_stone * 52.0, params.seed + 733u) - 0.45) * 0.00095;

    // Rare hairline stress fracture (~18% of stones)
    float crack_en = smoothstep(0.78, 0.88, sc.rndC.x);
    float crack_ang = sc.rndB.x * 3.14159;
    float2 c_nrm = float2(cos(crack_ang), sin(crack_ang));
    float c_jig = gradNoise3D(p_stone * 38.0, params.seed + 769u) * 0.0060
                + gradNoise3D(p_stone * 98.0, params.seed + 787u) * 0.0018;
    float c_dist = abs(dot(sc.local_m, c_nrm) + (sc.rndC.y - 0.5) * 0.014 + c_jig);
    float micro_frac = (1.0 - smoothstep(0.00025, 0.0010, c_dist)) * crack_en * stone_mask;
    float h_frac = -micro_frac * 0.00120;

    // Organic 1.8mm warped interlocking mineral grain + clean DSLR rock relief (ZERO noisy chatter!)
    float3 cry = evalMineralCrystal(p_m, 0.0018, params.seed + 811u);
    float g_sand = gradNoise3D(p_m * 240.0 + float3(2.9, 6.7, 1.1), params.seed + 839u);
    float g_fine = gradNoise3D(p_m * 460.0 + float3(7.4, 1.8, 5.3), params.seed + 877u);
    float sand_ridge = 1.0 - abs(g_sand * 1.50);
    float crystal_pit = smoothstep(0.80, 0.96, cry.x) * (1.0 - cry.z * 0.35);
    float h_grain = (cry.y - 0.5) * 0.00028 + g_fine * 0.00009 - crystal_pit * 0.00042;

    float h_stone = 0.0014 + h_stone_off + h_tilt + h_dome + h_facet
                  + rock_ledge * lerp(0.95, 0.70, crown_mask * polish) + rock_spall * 0.72
                  + h_frac - edge_chip_mask * 0.00170 + h_grain * lerp(1.10, 0.72, crown_mask * polish);

    // 3. RECESSED COMPACTED DRY DIRT, CRUMBLY CLODS & FINE SANDY GRIT JOINTS (-12 mm)
    float dirt_lump = fbm3(p_m * 24.0 + float3(5.1, 3.2, 8.4), params.seed + 907u) * 0.0017;
    float dirt_clod = (ridgedFbm3(p_m * 72.0, params.seed + 941u) - 0.45) * 0.00185;
    float dirt_grit = (ridgedFbm3(p_m * 165.0 + float3(3.1, 7.9, 2.4), params.seed + 953u) - 0.45) * 0.00110;
    float dirt_sand = (sand_ridge - 0.45) * 0.00048 + g_fine * 0.00024;
    float grit_chip = smoothstep(0.46, 0.80, gradNoise3D(p_m * 195.0, params.seed + 967u)) * joint_mask;

    float joint_trough = saturate(-stone_sdf / max(half_joint_m, 0.004));
    float h_joint = -lerp(j_depth * 0.66, j_depth + 0.0014, sqrt(joint_trough))
                  + dirt_lump + dirt_clod + dirt_grit + dirt_sand + grit_chip * 0.00125;
    h_joint = clamp(h_joint, -0.0120, -0.0038);

    float shoulder_t = saturate((stone_sdf + 0.0016) / (bevel_w + 0.0016));
    float shoulder_c = smoothstep(0.0, 1.0, shoulder_t);
    float h_total = clamp(lerp(h_joint, h_stone, shoulder_c), -0.0120, 0.0040);

    float seam_cav = saturate(joint_mask * (0.68 + 0.32 * saturate(1.0 - (-stone_sdf) / 0.0055))
                            + edge_zone * 0.24 * (1.0 - shoulder_c));
    float cavity_mask = saturate(max(seam_cav, micro_frac * 0.85));

    // 4. HIGH-CONTRAST PHOTOGRAPHIC MEDIEVAL STONE GEOLOGY & DRY COMPACTED DIRT ALBEDO
    float rock_type = sc.rndA.x;
    float tone_u    = sc.rndA.y;
    float3 col_basalt    = lerp(float3(0.046, 0.050, 0.058), float3(0.118, 0.122, 0.130), tone_u);
    float3 col_granite   = lerp(float3(0.118, 0.114, 0.106), float3(0.245, 0.232, 0.214), tone_u);
    float3 col_porphyry  = lerp(float3(0.168, 0.126, 0.096), float3(0.285, 0.224, 0.176), tone_u);
    float3 col_sandstone = lerp(float3(0.225, 0.178, 0.124), float3(0.375, 0.308, 0.232), tone_u);
    float3 col_limestone = lerp(float3(0.255, 0.240, 0.214), float3(0.395, 0.372, 0.334), tone_u);

    float3 stone_alb = col_granite;
    if (rock_type < 0.24)       stone_alb = col_basalt;
    else if (rock_type < 0.46)  stone_alb = col_granite;
    else if (rock_type < 0.66)  stone_alb = lerp(col_granite, col_porphyry, warmth);
    else if (rock_type < 0.88)  stone_alb = lerp(col_granite, col_sandstone, lerp(0.55, 1.0, warmth));
    else                        stone_alb = col_limestone;

    // Clean DSLR mineral speckles + warm iron-oxide patina + sunlit worn crown highlights
    float mottle = fbm3(p_stone * 10.5, params.seed + 971u);
    float vein   = fbm3(float3(rot2(p_stone.xy, sc.rndB.y * 3.14) * float2(16.0, 42.0), p_stone.z * 16.0), params.seed + 977u);
    float iron_patina = smoothstep(0.14, 0.62, fbm3(p_stone * 16.0 + float3(5.2, 1.4, 8.8), params.seed + 983u)) * sc.rndC.z * 0.45;
    float cry_str    = (rock_type < 0.46) ? 0.84 : 0.64;
    float quartz_hi  = smoothstep(0.76, 0.94, cry.x) * 0.25 * cry_str;
    float biotite_dk = smoothstep(0.20, 0.04, cry.x) * 0.28 * cry_str;
    float cry_mod    = (cry.y - 0.5) * 0.15 * cry_str + vein * 0.20 + g_fine * 0.07 + rock_ledge * 105.0;
    stone_alb *= (1.0 + mottle * 0.32 + cry_mod - biotite_dk - crystal_pit * 0.18 + crown_mask * 0.10);
    stone_alb = lerp(stone_alb, float3(0.22, 0.14, 0.078), iron_patina * warmth);
    stone_alb = lerp(stone_alb, stone_alb * 1.38 + float3(0.050, 0.046, 0.040), quartz_hi);

    stone_alb = lerp(stone_alb, stone_alb * 1.26 + float3(0.036, 0.032, 0.024), edge_chip_mask * 0.58);
    stone_alb *= (1.0 - micro_frac * 0.65);

    // Rich dark umber-brown compacted dry dirt joints + warm sunlit ochre sand ridges
    float dirt_macro = saturate(0.50 + fbm3(p_m * 2.8 + float3(8.2, 3.1, 4.9), params.seed + 997u) * 1.30);
    float3 dirt_dark = float3(0.034, 0.024, 0.017);
    float3 dirt_warm = float3(0.165, 0.114, 0.070);
    float3 dirt_dust = float3(0.315, 0.248, 0.174);
    float3 joint_alb = lerp(dirt_dark, dirt_warm, dirt_macro);
    joint_alb = lerp(joint_alb, dirt_dust, saturate(0.34 + dirt_clod * 300.0) * 0.52);
    joint_alb *= (1.0 + (sand_ridge - 0.45) * 0.45 + g_fine * 0.24 + dirt_grit * 240.0);
    joint_alb = lerp(joint_alb, float3(0.46, 0.41, 0.33), grit_chip * 0.58);

    float dust_skirt = saturate((1.0 - crown_mask) * 0.52 * (0.58 + 0.62 * dirt_macro)) * stone_mask;
    stone_alb = lerp(stone_alb, dirt_dust * 0.78, dust_skirt * 0.40);

    float3 alb = lerp(joint_alb, stone_alb, stone_mask);
    alb *= (1.0 - cavity_mask * 0.56);
    alb = clamp(alb, float3(0.030, 0.028, 0.026), float3(0.56, 0.52, 0.48));

    // 5. ROUGHNESS: WORN SATIN STONE CROWNS (0.58-0.72) VS MATTE DIRT JOINTS (0.88-0.96)
    float r_crown = lerp(0.71, 0.58, polish * lerp(0.65, 1.0, sc.rndC.y))
                  + (cry.y - 0.5) * 0.065 + crystal_pit * 0.055 - quartz_hi * 0.07;
    float r_edge  = lerp(0.79, 0.88, saturate(edge_chip_mask * 0.68 + dust_skirt * 0.62));
    float r_stone = clamp(lerp(r_edge, r_crown, crown_mask) + micro_frac * 0.16, 0.58, 0.88);
    float r_joint = clamp(lerp(0.90, 0.96, saturate(0.54 + g_sand * 0.26 - grit_chip * 0.14)), 0.88, 0.96);
    float r_total = clamp(lerp(r_joint, r_stone, stone_mask), 0.58, 0.96);

    CobblestoneInternal res;
    res.height_m = h_total; res.albedo_linear = alb; res.roughness = r_total;
    res.semantic_masks = float4(stone_mask, joint_mask, edge_chip_mask, cavity_mask);
    return res;
}

public float evalCobblestoneHeight(float3 p_m, CobblestoneParams params) {
    return evalCobblestoneInternal(p_m, params).height_m;
}

public CobblestoneSample evalCobblestone(float3 p_m, CobblestoneParams params) {
    CobblestoneInternal center = evalCobblestoneInternal(p_m, params);
    float eps = max(params.grad_eps_m, 1e-5);
    float inv2eps = 0.5 / eps;
    float3 grad = float3(
        evalCobblestoneHeight(p_m + float3(eps, 0.0, 0.0), params) - evalCobblestoneHeight(p_m - float3(eps, 0.0, 0.0), params),
        evalCobblestoneHeight(p_m + float3(0.0, eps, 0.0), params) - evalCobblestoneHeight(p_m - float3(0.0, eps, 0.0), params),
        evalCobblestoneHeight(p_m + float3(0.0, 0.0, eps), params) - evalCobblestoneHeight(p_m - float3(0.0, 0.0, eps), params)
    ) * inv2eps;

    CobblestoneSample s;
    s.height_m = center.height_m; s.roughness = center.roughness; s.metallic = 0.0; s._pad0 = 0.0;
    s.gradient_xyz_mag = float4(grad, length(grad));
    s.albedo_linear = float4(center.albedo_linear, 1.0);
    s.semantic_masks = center.semantic_masks;
    return s;
}

[shader("compute")]
[numthreads(1, 1, 1)]
public void evalCobblestoneBatch(
    uint3 tid : SV_DispatchThreadID,
    uniform CobblestoneParams params,
    StructuredBuffer<float4> inPositions,
    RWStructuredBuffer<CobblestoneSample> outSamples)
{
    uint idx = tid.x;
    outSamples[idx] = evalCobblestone(inPositions[idx].xyz, params);
}
