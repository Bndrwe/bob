// Aethera Procedural Material Surface Research — Dry Dirt & Angular Natural Gravel (Iter 4)
// Photographic Dry Mineral Soil & Power-Law Crushed/Weathered Gravel (2048px @ 0.44mm/texel):
//   - Dry matte warm beige-brown mineral soil (roughness 0.84-0.96, metallic=0.0, ZERO mud/plastic)
//     with bold macro dry-earth swells, sharp ridged dry clods, crisp 0.45-1.8 mm granular sand/silt
//     micro-relief (zero blurry airbrush!), and rich ochre/pale-dust/dark-loam macro breakup.
//   - Power-law angular gravel (hero 22-45 mm + medium 12-24 mm + fine 4-11 mm + grit 2-4 mm) via
//     irregular 5-plane polygonal contours & sharp multi-plane rock cleavage facets (sunlit vs
//     shadowed rock faces, ZERO round balls, ZERO uniform grid spacing, ZERO cliff artifacts).
//   - Physical soil embedding with deep natural contact-shadow crevices around stone bases and
//     fine dry mineral dust on lower stone skirts.
// License: MIT / Apache-2.0. Zero external textures.

module dirt_gravel;

public struct DirtGravelParams {
    public uint  seed;
    public float gravel_scale_m;
    public float fine_gravel_scale_m;
    public float gravel_coverage;
    public float soil_dryness;
    public float warmth;
    public float grad_eps_m;
    public float _pad0;
};

public struct DirtGravelSample {
    public float  height_m;
    public float  roughness;
    public float  metallic;
    public float  _pad0;
    public float4 gradient_xyz_mag;
    public float4 albedo_linear;
    public float4 semantic_masks;
};

public DirtGravelParams defaultDirtGravelParams(uint seed) {
    DirtGravelParams p;
    p.seed = seed; p.gravel_scale_m = 0.038; p.fine_gravel_scale_m = 0.0125;
    p.gravel_coverage = 0.80; p.soil_dryness = 0.88; p.warmth = 0.64;
    p.grad_eps_m = 0.00028; p._pad0 = 0.0;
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

static float fbm3(float3 p, uint seed) {
    float v = 0.0, amp = 0.5;
    for (int i = 0; i < 3; ++i) {
        v += amp * gradNoise3D(p, seed + uint(i) * 37u);
        p = p * 2.09 + float3(11.3, 7.1, 5.7);
        amp *= 0.5;
    }
    return v;
}

static float ridgedFbm3(float3 p, uint seed) {
    float sum = 0.0, amp = 0.56, w = 1.0;
    for (int i = 0; i < 3; ++i) {
        float n = clamp(1.0 - abs(gradNoise3D(p, seed + uint(i) * 53u) * 1.65), 0.0, 1.0);
        n = n * n * w;
        w = clamp(n * 1.82, 0.14, 1.0);
        sum += n * amp;
        p = p * 2.13 + float3(6.1, 12.7, 3.9);
        amp *= 0.48;
    }
    return sum;
}

static float2 rot2(float2 v, float a) {
    float s = sin(a), c = cos(a);
    return float2(c * v.x - s * v.y, s * v.x + c * v.y);
}

struct StoneHit {
    float  height_m;
    float  mask;
    float  contact_occ;
    float  stone_id;
    float  tone_id;
    float  dust_coat;
    float  facet_lit;
};

static StoneHit evalAngularStoneLayer(
    float3 p_m, float cell_m, float rot_angle, float max_h_m,
    float occ_prob, float clump_val, uint seed
) {
    float2 q = rot2(p_m.xy + float2(p_m.z * 0.61, -p_m.z * 0.47), rot_angle) / cell_m;
    int2 base = int2(floor(q));
    float2 fq = frac(q);

    StoneHit best;
    best.height_m = 0.0; best.mask = 0.0; best.contact_occ = 0.0;
    best.stone_id = 0.5; best.tone_id = 0.5; best.dust_coat = 0.0; best.facet_lit = 0.5;
    float contact_acc = 0.0;

    for (int dy = -1; dy <= 1; ++dy) {
        for (int dx = -1; dx <= 1; ++dx) {
            int2 cell = base + int2(dx, dy);
            float3 r0 = hash3f(int3(cell.x, cell.y, 17), seed);
            float3 r1 = hash3f(int3(cell.x, cell.y, 53), seed + 131u);
            float3 r2 = hash3f(int3(cell.x, cell.y, 89), seed + 257u);

            float local_prob = saturate(occ_prob * (0.34 + 1.18 * clump_val));
            if (r0.z > local_prob) continue;

            float2 center = float2(dx, dy) + lerp(float2(0.18, 0.18), float2(0.82, 0.82), r0.xy);
            float2 dvec   = fq - center;
            float ang     = r1.x * 6.2831853;
            float2 loc    = rot2(dvec, ang);
            float aspect  = lerp(1.08, 1.50, r1.y);
            loc.x /= aspect;

            // Power-law stone radii (many small angular shards + bold hero stones)
            float sz_u = r1.z * r1.z;
            float rad  = lerp(0.19, 0.40, sz_u) * lerp(0.86, 1.08, clump_val);

            float2 chip = float2(
                gradNoise3D(float3(loc * 5.4 + r2.xy * 11.0, r2.z * 7.0), seed + 409u),
                gradNoise3D(float3(loc * 5.4 + r2.yz * 13.0, r2.x * 9.0), seed + 433u)
            ) * (0.072 * rad);
            float2 lp = loc + chip;

            float a0 = r2.x * 1.25;
            float e0 = dot(lp, float2(cos(a0),        sin(a0)))        / (rad * lerp(0.76, 1.16, r0.x));
            float e1 = dot(lp, float2(cos(a0 + 1.18), sin(a0 + 1.18))) / (rad * lerp(0.76, 1.14, r1.x));
            float e2 = dot(lp, float2(cos(a0 + 2.48), sin(a0 + 2.48))) / (rad * lerp(0.80, 1.16, r2.y));
            float e3 = dot(lp, float2(cos(a0 + 3.74), sin(a0 + 3.74))) / (rad * lerp(0.76, 1.14, r0.y));
            float e4 = dot(lp, float2(cos(a0 + 5.02), sin(a0 + 5.02))) / (rad * lerp(0.78, 1.15, r2.z));

            float m_raw = max(max(max(e0, e1), max(e2, e3)), e4);
            float sm_w = exp(20.0 * (e0 - m_raw)) + exp(20.0 * (e1 - m_raw)) + exp(20.0 * (e2 - m_raw))
                       + exp(20.0 * (e3 - m_raw)) + exp(20.0 * (e4 - m_raw));
            float poly_d = m_raw + log(max(sm_w, 1e-6)) * (1.0 / 20.0);

            // Deep organic contact-shadow crevice around stone base
            float moat_n = 0.62 + 0.58 * gradNoise3D(p_m * 105.0 + r2 * 7.0, seed + 479u);
            float moat = exp(-8.0 * (poly_d - 1.02) * (poly_d - 1.02)) * (0.52 + 0.48 * sz_u) * saturate(moat_n);
            contact_acc = max(contact_acc, moat);

            if (poly_d < 1.04) {
                // Crisp solid rock rim embedded in soil (zero fuzzy/melted borders, zero cliff artifacts!)
                float side_bevel = saturate(1.0 - smoothstep(0.74, 1.02, poly_d));
                float2 norm_lp = lp / max(rad, 1e-4);

                // Razor-crisp 3-plane fractured rock cleavage (strong sunlit vs shadowed faces!)
                float2 tilt1 = (r0.xy - 0.5) * 1.65;
                float2 tilt2 = (r2.yz - 0.5) * 1.75;
                float f_top1 = 0.96 - dot(norm_lp, tilt1) * 0.62;
                float f_top2 = 0.92 - dot(norm_lp, tilt2) * 0.68;
                float f_top3 = 0.90 + 0.28 * (1.0 - poly_d);
                float f_min = min(min(f_top1, f_top2), f_top3);
                float f_sm  = f_min - log(
                    exp(-22.0 * (f_top1 - f_min)) +
                    exp(-22.0 * (f_top2 - f_min)) +
                    exp(-22.0 * (f_top3 - f_min))
                ) * (1.0 / 22.0);

                float rock_ridge = ridgedFbm3(p_m * (3.6 / max(cell_m, 0.002)) + r2 * 13.0, seed + 521u);
                float h_norm = saturate(f_sm + (rock_ridge - 0.45) * 0.26 * side_bevel) * pow(side_bevel, 0.70);
                float embed_scale = lerp(0.60, 1.08, r2.y) * lerp(0.68, 1.06, sz_u);
                float h_m = h_norm * max_h_m * embed_scale;

                if (h_m > best.height_m) {
                    best.height_m  = h_m;
                    best.mask      = saturate(1.0 - smoothstep(0.90, 1.02, poly_d));
                    best.stone_id  = r2.x;
                    best.tone_id   = r2.z;
                    best.dust_coat = saturate(smoothstep(0.64, 0.98, poly_d) * 0.62 + (1.0 - h_norm) * 0.24);
                    best.facet_lit = saturate(0.42 + (f_sm - 0.70) * 1.95 + (rock_ridge - 0.45) * 0.55);
                }
            }
        }
    }

    best.contact_occ = saturate(contact_acc);
    return best;
}

struct DirtGravelInternal {
    float  height_m;
    float3 albedo_linear;
    float  roughness;
    float4 semantic_masks;
};

static DirtGravelInternal evalDirtGravelInternal(float3 p_m, DirtGravelParams params) {
    float gs_med  = max(params.gravel_scale_m, 0.014);
    float gs_fine = max(params.fine_gravel_scale_m, 0.005);
    float cov     = saturate(params.gravel_coverage);
    float dryness = saturate(params.soil_dryness);
    float warmth  = saturate(params.warmth);

    // 1. MACRO DRY SOIL TOPOGRAPHY, SHARP EARTH CLODS & CRISP 0.45-1.8mm SAND GRAIN
    float3 warp_macro = float3(
        fbm3(p_m * 2.2, params.seed + 11u),
        fbm3(p_m * 2.2 + float3(7.3, 4.1, 2.9), params.seed + 29u),
        fbm3(p_m * 2.2 + float3(3.1, 9.7, 6.2), params.seed + 43u)
    );
    float3 p_warped = p_m + warp_macro * 0.055;

    float macro_swell = fbm3(p_warped * 2.8, params.seed + 67u);
    float meso_lump   = fbm3(p_warped * 11.0 + float3(5.2, 8.7, 1.9), params.seed + 97u);
    float clod_ridge  = ridgedFbm3(p_m * 26.0 + warp_macro * 0.55, params.seed + 127u);
    float micro_clod  = ridgedFbm3(p_m * 74.0 + warp_macro * 0.80, params.seed + 139u);

    float clump_n      = fbm3(p_warped * 3.5 + float3(12.1, 3.4, 6.8), params.seed + 151u);
    float gravel_clump = saturate(0.52 + clump_n * 0.96 - macro_swell * 0.24);

    // Clean DSLR-sharp mineral sand & dry silt micro-relief (3-6px crisp grain, ZERO sensor speckle!)
    float grain_coarse = gradNoise3D(p_m * 165.0 + warp_macro * 0.7, params.seed + 181u);
    float grain_sand   = gradNoise3D(p_m * 340.0 + float3(3.7, 9.1, 2.4), params.seed + 211u);
    float grain_silt   = gradNoise3D(p_m * 620.0 + float3(8.3, 1.5, 6.2), params.seed + 241u);
    float sand_ridge   = 1.0 - abs(grain_sand * 1.55);
    float silt_ridge   = 1.0 - abs(grain_silt * 1.40);
    float sand_spark   = gradNoise3D(p_m * 520.0 + float3(4.1, 6.9, 1.3), params.seed + 271u);

    float dry_crevice = pow(saturate(1.0 - clod_ridge * 1.48), 2.0) * 0.96;
    float hollow_dip  = smoothstep(0.10, -0.36, macro_swell) * 0.92;

    float h_soil = -0.0031
        + macro_swell * 0.0044 + meso_lump * 0.0022
        + (clod_ridge - 0.45) * 0.00185 + (micro_clod - 0.45) * 0.00088
        + grain_coarse * 0.00054 + (sand_ridge - 0.45) * 0.00030 + (silt_ridge - 0.45) * 0.00010
        - dry_crevice * 0.00175 - hollow_dip * 0.00145;

    // 2. POWER-LAW ANGULAR GRAVEL LAYERS (Medium 15-40mm + Fine 5-14mm + Grit 2-5mm)
    float3 p_st = p_m + warp_macro * 0.020;
    StoneHit st_med  = evalAngularStoneLayer(p_st, gs_med, 0.37, 0.0078, 0.58 * cov, gravel_clump, params.seed + 307u);
    StoneHit st_fine = evalAngularStoneLayer(p_st + float3(0.017, 0.023, 0.011), gs_fine, 1.49, 0.0042, 0.78 * cov, saturate(gravel_clump * 0.82 + 0.22), params.seed + 419u);
    StoneHit st_grit = evalAngularStoneLayer(p_st + float3(0.009, -0.013, 0.007), gs_fine * 0.45, 2.63, 0.00210, 0.86 * cov, saturate(gravel_clump * 0.65 + 0.36), params.seed + 541u);

    float moat_dip = (st_med.contact_occ * 0.00135 + st_fine.contact_occ * 0.00068) * (1.0 - max(st_med.mask, st_fine.mask));
    float h_stone_max = max(st_med.height_m, max(st_fine.height_m, st_grit.height_m));
    float h_total = clamp(h_soil - moat_dip + h_stone_max, -0.0085, 0.0085);

    float w_med  = st_med.mask * step(max(st_fine.height_m, st_grit.height_m) - 1e-5, st_med.height_m);
    float w_fine = (1.0 - w_med) * st_fine.mask * step(st_grit.height_m - 1e-5, st_fine.height_m);
    float w_grit = (1.0 - w_med) * (1.0 - w_fine) * st_grit.mask;
    float w_stone = saturate(w_med + w_fine + w_grit);
    float w_soil  = saturate(1.0 - w_stone);

    float active_sid  = (w_med > 0.5) ? st_med.stone_id  : ((w_fine > 0.5) ? st_fine.stone_id  : st_grit.stone_id);
    float active_tid  = (w_med > 0.5) ? st_med.tone_id   : ((w_fine > 0.5) ? st_fine.tone_id   : st_grit.tone_id);
    float active_dust = (w_med > 0.5) ? st_med.dust_coat : ((w_fine > 0.5) ? st_fine.dust_coat : st_grit.dust_coat);
    float active_flit = (w_med > 0.5) ? st_med.facet_lit : ((w_fine > 0.5) ? st_fine.facet_lit : st_grit.facet_lit);

    // Deep physical contact cavity around stones + shadowed dry earth crevices
    float stone_moat  = saturate(st_med.contact_occ * 0.98 + st_fine.contact_occ * 0.70 + st_grit.contact_occ * 0.34);
    float soil_cav    = saturate(dry_crevice * 0.95 + hollow_dip * 0.62);
    float cavity_mask = saturate(max(stone_moat * (1.0 - w_med * 0.74), soil_cav * w_soil));

    // 3. HIGH-CONTRAST PHOTOGRAPHIC WARM DRY EARTH & ANGULAR GRAVEL ALBEDO
    float macro_patch = saturate(0.50 + fbm3(p_warped * 1.8 + float3(9.4, 2.7, 5.1), params.seed + 613u) * 1.25);
    float dry_patch   = saturate(0.50 + fbm3(p_warped * 4.6 + float3(2.1, 11.4, 3.8), params.seed + 647u) * 1.05);

    float3 soil_dark  = float3(0.052, 0.036, 0.025); // deep dry brown humic hollows
    float3 soil_ochre = float3(0.185, 0.125, 0.076); // rich warm ochre-sienna dry dirt
    float3 soil_beige = float3(0.325, 0.256, 0.178); // sun-baked warm beige dry dust
    float3 soil_pale  = float3(0.520, 0.455, 0.365); // bright dry quartz/calcite sand specks

    float3 alb_soil = lerp(soil_dark, soil_ochre, saturate(macro_patch * 0.82 + dryness * 0.18));
    alb_soil = lerp(alb_soil, soil_beige, saturate(dry_patch * 0.72 + (macro_swell + 0.34) * 0.56) * lerp(0.65, 1.0, warmth));

    // Clean DSLR-sharp micro-granular contrast on bare soil (zero digital speckle noise)
    float soil_mod = (clod_ridge - 0.45) * 0.50 + grain_coarse * 0.30 + (sand_ridge - 0.45) * 0.22 + (silt_ridge - 0.45) * 0.10;
    alb_soil *= (1.0 + soil_mod);
    alb_soil = lerp(alb_soil, soil_pale, smoothstep(0.34, 0.76, sand_spark) * 0.26);
    alb_soil *= (1.0 - smoothstep(0.38, 0.78, -sand_spark) * 0.18);

    // High-contrast natural crushed/weathered gravel geology + internal crystalline rock grain
    float3 col_sandstone = lerp(float3(0.185, 0.136, 0.088), float3(0.465, 0.385, 0.284), active_tid);
    float3 col_granite   = lerp(float3(0.090, 0.088, 0.085), float3(0.355, 0.346, 0.326), active_tid);
    float3 col_quartz    = lerp(float3(0.405, 0.376, 0.332), float3(0.625, 0.595, 0.542), active_tid);
    float3 col_basalt    = lerp(float3(0.036, 0.034, 0.033), float3(0.086, 0.080, 0.075), active_tid);

    float3 alb_stone = col_sandstone;
    if (active_sid > 0.36 && active_sid <= 0.66)      alb_stone = col_granite;
    else if (active_sid > 0.66 && active_sid <= 0.84) alb_stone = col_quartz;
    else if (active_sid > 0.84)                       alb_stone = col_basalt;

    // Internal rock mineral grain, chipped cleavage ridge highlights & dry dust skirt
    float rock_speckle = grain_coarse * 0.22 + (sand_ridge - 0.45) * 0.28 + grain_silt * 0.16;
    float ridge_chip_hi = smoothstep(0.66, 0.94, active_flit) * 0.26;
    alb_stone *= (0.58 + 0.78 * active_flit + rock_speckle + ridge_chip_hi);
    alb_stone = lerp(alb_stone, soil_beige * 0.86, active_dust * 0.44 * dryness);

    float3 alb = lerp(alb_soil, alb_stone, w_stone);
    alb *= (1.0 - cavity_mask * 0.80);
    alb = clamp(alb, float3(0.032, 0.030, 0.028), float3(0.64, 0.60, 0.54));

    // 4. STRICTLY MATTE MINERAL ROUGHNESS (0.84 - 0.96, ZERO mud / plastic)
    float r_soil  = lerp(0.90, 0.96, saturate(0.55 + dryness * 0.30 + grain_sand * 0.22));
    float r_stone = lerp(0.84, 0.92, saturate(0.36 + active_dust * 0.48 + grain_silt * 0.20));
    float r_total = clamp(lerp(lerp(r_soil, r_stone, w_stone), 0.958, cavity_mask * 0.62), 0.84, 0.96);

    DirtGravelInternal res;
    res.height_m = h_total; res.albedo_linear = alb; res.roughness = r_total;
    res.semantic_masks = float4(w_med, w_fine + w_grit * 0.5, w_soil, cavity_mask);
    return res;
}

public float evalDirtGravelHeight(float3 p_m, DirtGravelParams params) {
    return evalDirtGravelInternal(p_m, params).height_m;
}

public DirtGravelSample evalDirtGravel(float3 p_m, DirtGravelParams params) {
    DirtGravelInternal center = evalDirtGravelInternal(p_m, params);
    float eps = max(params.grad_eps_m, 1e-5);
    float inv2eps = 0.5 / eps;
    float3 grad = float3(
        evalDirtGravelHeight(p_m + float3(eps, 0.0, 0.0), params) - evalDirtGravelHeight(p_m - float3(eps, 0.0, 0.0), params),
        evalDirtGravelHeight(p_m + float3(0.0, eps, 0.0), params) - evalDirtGravelHeight(p_m - float3(0.0, eps, 0.0), params),
        evalDirtGravelHeight(p_m + float3(0.0, 0.0, eps), params) - evalDirtGravelHeight(p_m - float3(0.0, 0.0, eps), params)
    ) * inv2eps;

    DirtGravelSample s;
    s.height_m = center.height_m; s.roughness = center.roughness; s.metallic = 0.0; s._pad0 = 0.0;
    s.gradient_xyz_mag = float4(grad, length(grad));
    s.albedo_linear    = float4(center.albedo_linear, 1.0);
    s.semantic_masks   = center.semantic_masks;
    return s;
}

[shader("compute")]
[numthreads(1, 1, 1)]
public void evalDirtGravelBatch(
    uint3 tid : SV_DispatchThreadID,
    uniform DirtGravelParams params,
    StructuredBuffer<float4> inPositions,
    RWStructuredBuffer<DirtGravelSample> outSamples)
{
    uint idx = tid.x;
    outSamples[idx] = evalDirtGravel(inPositions[idx].xyz, params);
}
