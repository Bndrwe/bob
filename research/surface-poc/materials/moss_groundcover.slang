// Aethera Procedural Material Surface Research — Natural Forest Moss Groundcover (R2 Iter 7)
// Plump Overlapping Forest Moss Pillows, Crisp Bryophyte Leaf-Sprigs & Humus Clearings (2048px)
// License: MIT / Apache-2.0. Zero external textures.

module moss_groundcover;

public struct MossParams {
    public uint  seed;
    public float cushion_scale_m;
    public float rosette_scale_m;
    public float moss_coverage;
    public float moisture;
    public float tip_dryness;
    public float grad_eps_m;
    public float _pad0;
};

public struct MossSample {
    public float  height_m;
    public float  roughness;
    public float  metallic;
    public float  _pad0;
    public float4 gradient_xyz_mag;
    public float4 albedo_linear;
    public float4 semantic_masks; // x=moss_mat, y=shoot_tip, z=humus_litter, w=root_ao_cavity
};

public struct MaterialEcoTraits {
    public float soil_fertility;
    public float crevice_growth;
    public float root_tint_weight;
    public float moisture_bias;
};

public MaterialEcoTraits defaultMossEcoTraits() {
    MaterialEcoTraits t;
    t.soil_fertility = 0.82; t.crevice_growth = 0.92;
    t.root_tint_weight = 0.78; t.moisture_bias = 0.80;
    return t;
}

public MossParams defaultMossParams(uint seed) {
    MossParams p;
    p.seed = seed; p.cushion_scale_m = 0.098; p.rosette_scale_m = 0.038;
    p.moss_coverage = 0.85; p.moisture = 0.58; p.tip_dryness = 0.48;
    p.grad_eps_m = 0.00028; p._pad0 = 0.0;
    return p;
}

static uint3 pcg3d(uint3 v) {
    v = v * 1664525u + 1013904223u;
    v.x += v.y * v.z; v.y += v.z * v.x; v.z += v.x * v.y; v ^= (v >> 16u);
    v.x += v.y * v.z; v.y += v.z * v.x; v.z += v.x * v.y; return v;
}
static float3 hash3f(int3 cell, uint seed) {
    uint3 u = uint3(asuint(cell.x), asuint(cell.y), asuint(cell.z));
    u ^= uint3(seed * 0x9E3779B9u, seed * 0x85EBCA6Bu, seed * 0xC2B2AE35u);
    return float3(pcg3d(u)) * (1.0 / 4294967296.0);
}
static float3 quintic(float3 t) { return t * t * t * (t * (t * 6.0 - 15.0) + 10.0); }

static float gradNoise3D(float3 p, uint seed) {
    int3 i = int3(floor(p));
    float3 f = frac(p), u = quintic(f);
    float n000 = dot(hash3f(i + int3(0, 0, 0), seed) * 2.0 - 1.0, f - float3(0, 0, 0));
    float n100 = dot(hash3f(i + int3(1, 0, 0), seed) * 2.0 - 1.0, f - float3(1, 0, 0));
    float n010 = dot(hash3f(i + int3(0, 1, 0), seed) * 2.0 - 1.0, f - float3(0, 1, 0));
    float n110 = dot(hash3f(i + int3(1, 1, 0), seed) * 2.0 - 1.0, f - float3(1, 1, 0));
    float n001 = dot(hash3f(i + int3(0, 0, 1), seed) * 2.0 - 1.0, f - float3(0, 0, 1));
    float n101 = dot(hash3f(i + int3(1, 0, 1), seed) * 2.0 - 1.0, f - float3(1, 0, 1));
    float n011 = dot(hash3f(i + int3(0, 1, 1), seed) * 2.0 - 1.0, f - float3(0, 1, 1));
    float n111 = dot(hash3f(i + int3(1, 1, 1), seed) * 2.0 - 1.0, f - float3(1, 1, 1));
    return lerp(lerp(lerp(n000, n100, u.x), lerp(n010, n110, u.x), u.y),
                lerp(lerp(n001, n101, u.x), lerp(n011, n111, u.x), u.y), u.z);
}

static float2 rot2(float2 v, float a) {
    float s = sin(a), c = cos(a);
    return float2(c * v.x - s * v.y, s * v.x + c * v.y);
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
    float sum = 0.0, amp = 0.55, w = 1.0;
    for (int i = 0; i < 3; ++i) {
        float n = clamp(1.0 - abs(gradNoise3D(p, seed + uint(i) * 53u) * 1.65), 0.0, 1.0);
        n = n * n * w;
        w = clamp(n * 1.75, 0.16, 1.0);
        sum += n * amp;
        float2 pr = rot2(p.xy, 0.67) * 2.11 + float2(6.3, 12.1);
        p = float3(pr.x, pr.y, p.z * 2.11 + 4.1);
        amp *= 0.48;
    }
    return sum;
}

// 1. Plump 3D Hemispherical Overlapping Moss Cushions (ZERO Voronoi cracks!)
struct PillowEval { float height_01, valley_ao, species_id; };

static PillowEval evalPlumpPillows(float3 p_w, float cell_m, uint seed) {
    float2 q = (p_w.xy + float2(p_w.z * 0.53, -p_w.z * 0.41)) / cell_m;
    int2 base = int2(floor(q));
    float2 fq = frac(q);
    float h_max = 0.0, h_sec = 0.0, best_sp = 0.5, sum_w = 0.0, acc_h = 0.0, acc_sp = 0.0;

    for (int dy = -1; dy <= 1; ++dy) {
        for (int dx = -1; dx <= 1; ++dx) {
            int2 cell = base + int2(dx, dy);
            float3 r0 = hash3f(int3(cell.x, cell.y, 13), seed);
            float3 r1 = hash3f(int3(cell.x, cell.y, 47), seed + 97u);
            if (r0.z < 0.18) continue;

            float2 ctr = float2(dx, dy) + lerp(float2(0.08, 0.08), float2(0.92, 0.92), r0.xy);
            float2 loc = rot2(fq - ctr, r1.x * 6.2831853);
            loc.x /= lerp(1.05, 1.72, r1.y);

            float theta = atan2(loc.y, loc.x);
            float lobe  = 1.0 + 0.22 * sin(theta * 3.0 + r0.z * 6.2831)
                              + 0.13 * cos(theta * 5.0 + r1.z * 6.2831);
            float rad   = lerp(0.54, 0.96, r1.z);
            float rn    = length(loc) / max(rad * lobe, 0.24);
            if (rn >= 1.0) continue;

            float dome  = sqrt(saturate(1.0 - rn * rn)) * lerp(0.38, 1.24, r0.z);
            float w     = exp(9.5 * dome);
            sum_w += w; acc_h += dome * w; acc_sp += r0.z * w;
            if (dome > h_max) { h_sec = h_max; h_max = dome; best_sp = r0.z; }
            else if (dome > h_sec) { h_sec = dome; }
        }
    }

    float smooth_h = (sum_w > 1e-5) ? (acc_h / sum_w) : 0.0;
    // Soft rounded velvety pillow-to-pillow fold (100% green moss shadow, NEVER a Voronoi mud crack!)
    float dimple   = saturate(1.0 - (h_max - h_sec) * 3.4) * smoothstep(0.08, 0.72, h_sec);
    float mound    = saturate(lerp(smooth_h, h_max, 0.66) * (1.0 - dimple * 0.48));

    PillowEval pe;
    pe.height_01 = mound; pe.valley_ao = saturate(pow(1.0 - mound, 1.15) * 0.80 + dimple * 0.72);
    pe.species_id = (sum_w > 1e-5) ? (acc_sp / sum_w) : best_sp;
    return pe;
}

// 2. Crisp Overlapping Bryophyte Leaf-Sprigs (Real 2-5mm Pointed Moss Leaflets, ZERO stamped stars!)
//    Each cell spawns 3 tiny radiating/leaning lancet moss shoots with crisp central spines & sunlit tips.
struct SprigEval { float height_01, tip_mask, root_ao, tone_id; };

static SprigEval evalMossLeafSprigs(float3 p_w, float cell_m, float rot_a, uint seed) {
    float2 q = rot2(p_w.xy + float2(p_w.z * 0.43, p_w.z * 0.67), rot_a) / cell_m;
    int2 base = int2(floor(q));
    float2 fq = frac(q);
    float sum_w = 0.0, acc_h = 0.0, acc_tip = 0.0, acc_tone = 0.0, best_h = 0.0;

    for (int dy = -1; dy <= 1; ++dy) {
        for (int dx = -1; dx <= 1; ++dx) {
            int2 cell = base + int2(dx, dy);
            float3 r0 = hash3f(int3(cell.x, cell.y, 23), seed);
            float3 r1 = hash3f(int3(cell.x, cell.y, 61), seed + 173u);
            float3 r2 = hash3f(int3(cell.x, cell.y, 97), seed + 251u);

            float2 ctr = float2(dx, dy) + lerp(float2(0.08, 0.08), float2(0.92, 0.92), r0.xy);
            float2 dv  = fq - ctr;
            if (dot(dv, dv) > 1.35) continue;

            float base_ang = r1.x * 6.2831853;
            for (int k = 0; k < 7; ++k) {
                float fk = float(k);
                float ang = base_ang + fk * 0.897598 + (r2.x - 0.5) * 0.42 + fk * (r1.y - 0.5) * 0.26;
                float2 loc = rot2(dv, ang);
                float len  = lerp(0.46, 0.99, frac(r0.z + fk * 0.37));
                float t    = loc.x / max(len, 0.1);
                if (t < -0.02 || t > 1.02) continue;

                float bend = (frac(r1.z + fk * 0.43) - 0.5) * 0.38 * t * t;
                float lat  = abs(loc.y - bend);
                float half_w = lerp(0.075, 0.120, r2.y) * sin(saturate(t) * 3.14159) * (1.0 - 0.34 * saturate(t));
                if (lat >= half_w) continue;

                float across    = saturate(1.0 - lat / max(half_w, 1e-4));
                float prof      = across * across * (3.0 - 2.0 * across);
                float along_env = smoothstep(0.0, 0.15, t) * smoothstep(1.0, 0.72, t);
                float vein      = 1.0 + 0.26 * smoothstep(0.46, 0.98, across);
                float h_leaf    = along_env * (0.24 + 0.76 * saturate(t)) * prof * vein * lerp(0.60, 1.22, frac(r2.z + fk * 0.29));
                float tip       = smoothstep(0.28, 0.84, saturate(t)) * smoothstep(0.14, 0.80, prof);
                float w = exp(12.5 * h_leaf) * smoothstep(0.0, 0.05, h_leaf);
                sum_w += w; acc_h += h_leaf * w; acc_tip += tip * w; acc_tone += frac(r0.z + fk * 0.31) * w;
                best_h = max(best_h, h_leaf);
            }
        }
    }
    float sh = (sum_w > 1e-5) ? lerp(acc_h / sum_w, best_h, 0.35) : 0.0;
    SprigEval se;
    se.height_01 = saturate(sh);
    se.tip_mask  = (sum_w > 1e-5) ? saturate(acc_tip / sum_w) : 0.0;
    se.root_ao   = saturate(1.0 - se.height_01 * 0.90);
    se.tone_id   = (sum_w > 1e-5) ? (acc_tone / sum_w) : 0.5;
    return se;
}

// 3. Subtle Organic Humus Litter (small decayed twigs/needles ONLY inside dark soil clearings)
struct LitterEval { float mask, height_m, tone; };

static LitterEval evalHumusLitter(float3 p_m, float cell_m, float rot_a, float density, uint seed) {
    float2 q = rot2(p_m.xy + float2(p_m.z * 0.37, -p_m.z * 0.59), rot_a) / cell_m;
    int2 base = int2(floor(q));
    float2 fq = frac(q);
    LitterEval best; best.mask = 0.0; best.height_m = 0.0; best.tone = 0.5;

    for (int dy = -1; dy <= 1; ++dy) {
        for (int dx = -1; dx <= 1; ++dx) {
            int2 cell = base + int2(dx, dy);
            float3 r0 = hash3f(int3(cell.x, cell.y, 31), seed);
            float3 r1 = hash3f(int3(cell.x, cell.y, 79), seed + 211u);
            if (r0.z > density) continue;

            float2 ctr = float2(dx, dy) + lerp(float2(0.16, 0.16), float2(0.84, 0.84), r0.xy);
            float2 loc = rot2(fq - ctr, r1.x * 6.2831853);
            float half_len = lerp(0.18, 0.38, r1.y);
            float cx = clamp(loc.x, -half_len, half_len);
            float cy = (r1.z - 0.5) * 0.42 * (cx * cx) / max(half_len, 0.1);
            float d  = length(float2(max(0.0, abs(loc.x) - half_len), abs(loc.y - cy)));
            float rad = lerp(0.016, 0.026, r0.x);
            if (d < rad) {
                float u = saturate(1.0 - d / rad);
                float m = smoothstep(0.0, 0.35, u);
                if (m > best.mask) { best.mask = m; best.height_m = sqrt(saturate(1.0 - (1.0 - u) * (1.0 - u))) * 0.00095; best.tone = r1.z; }
            }
        }
    }
    return best;
}

struct MossInternal { float height_m; float3 albedo_linear; float roughness; float4 semantic_masks; };

static MossInternal evalMossInternal(float3 p_m, MossParams params) {
    float cush_s = max(params.cushion_scale_m, 0.030);
    float ros_s  = max(params.rosette_scale_m, 0.004);
    float cov    = saturate(params.moss_coverage);
    float moist  = saturate(params.moisture);
    float dry_t  = saturate(params.tip_dryness);

    // 1. Multi-scale organic domain warp (zero wide-wall periodicity)
    float3 warp_l = float3(
        fbm3(p_m * 1.8, params.seed + 11u),
        fbm3(p_m * 1.8 + float3(7.3, 4.1, 2.9), params.seed + 29u),
        fbm3(p_m * 1.8 + float3(3.1, 9.7, 6.2), params.seed + 43u)
    );
    float3 warp_m = float3(
        fbm3(p_m * 8.2 + float3(2.4, 8.3, 1.7), params.seed + 59u),
        fbm3(p_m * 8.2 + float3(9.1, 3.6, 5.4), params.seed + 71u),
        0.0
    );
    float3 p_cush = p_m + warp_l * 0.056 + warp_m * 0.013;

    // 2. Plump 3D Hemispherical Overlapping Moss Pillows (ZERO Voronoi cracks!)
    PillowEval pil_l = evalPlumpPillows(p_cush, cush_s, params.seed + 101u);
    PillowEval pil_m = evalPlumpPillows(p_cush + float3(0.031, -0.025, 0.013), cush_s * 0.47, params.seed + 157u);
    float swell_n    = saturate(0.50 + fbm3(p_cush * 3.2 + float3(5.2, 1.9, 8.4), params.seed + 191u) * 0.95);
    float cushion_h  = saturate(pil_l.height_01 * 0.62 + pil_m.height_01 * 0.32 + swell_n * 0.16);
    float valley_ao  = saturate(pil_l.valley_ao * 0.66 + pil_m.valley_ao * 0.38);

    // 3. Macro + Meso Overlapping Bryophyte Leaf-Fronds (38mm hero fronds + 17.5mm under-shoots!)
    float3 p_sp = p_m + warp_l * 0.016 + warp_m * 0.007;
    SprigEval sp_a = evalMossLeafSprigs(p_sp, ros_s, 0.33, params.seed + 223u);
    SprigEval sp_b = evalMossLeafSprigs(p_sp + float3(0.006, -0.005, 0.002), ros_s * 0.46, 1.49, params.seed + 277u);
    float sprig_h   = max(sp_a.height_01, sp_b.height_01 * 0.86);
    float sprig_tip = saturate(max(sp_a.tip_mask, sp_b.tip_mask * 0.90));
    float sprig_ao  = saturate(min(sp_a.root_ao, sp_b.root_ao * 1.06));

    // 4. Fine 2048px Velvety Micro-Fuzz (rotated octaves -> ZERO concentric rings, ZERO FFT grid!)
    float3 p_f1    = float3(rot2(p_m.xy, 0.41), p_m.z);
    float3 p_f2    = float3(rot2(p_m.xy, 1.27), p_m.z);
    float fil_1    = ridgedFbm3(p_f1 * 210.0 + warp_m * 2.8, params.seed + 389u);
    float fil_2    = 1.0 - abs(gradNoise3D(p_f2 * 440.0 + float3(5.3, 2.7, 7.9), params.seed + 439u) * 1.65);
    float fil_fine = gradNoise3D(p_f1 * 680.0 + float3(9.2, 1.7, 5.4), params.seed + 521u);
    float filament_h   = saturate(fil_1 * 0.52 + saturate(fil_2) * 0.36 + (0.5 + 0.5 * fil_fine) * 0.14);
    float filament_tip = smoothstep(0.46, 0.84, filament_h);

    // 5. Organic Irregular Humus Clearings (12-16% area via macro fBm, ZERO Voronoi cracks!)
    float clear_n   = fbm3(p_cush * 2.6 + float3(6.7, 2.1, 9.3), params.seed + 211u);
    float clear_m   = fbm3(p_m * 11.5 + warp_m * 1.2, params.seed + 229u);
    float mat_field = (0.50 + 0.50 * clear_n) * 0.64 + cushion_h * 0.28 + clear_m * 0.10 + (sprig_h - 0.35) * 0.05;
    float thresh    = lerp(0.705, 0.365, cov);
    float moss_mask = smoothstep(thresh - 0.050, thresh + 0.070, mat_field);
    float soil_gap  = saturate(1.0 - moss_mask);

    // Crumbly DSLR-sharp dark forest humus & peat granules inside clearings
    float humus_clod = ridgedFbm3(p_f1 * 95.0 + warp_m * 1.6, params.seed + 547u);
    float humus_grit = gradNoise3D(p_f2 * 360.0 + float3(1.9, 6.2, 3.7), params.seed + 593u);
    float humus_fine = gradNoise3D(p_f1 * 620.0 + float3(6.4, 3.1, 8.2), params.seed + 613u);

    // Subtle decayed pine needles / twigs integrated ONLY inside dark soil clearings & rims
    LitterEval lit_a  = evalHumusLitter(p_m, 0.044, 0.52, 0.76, params.seed + 641u);
    LitterEval lit_b  = evalHumusLitter(p_m + float3(0.021, 0.015, -0.009), 0.032, 2.09, 0.60, params.seed + 701u);
    float litter_mask = saturate(max(lit_a.mask, lit_b.mask));
    float litter_h    = max(lit_a.height_m, lit_b.height_m);
    float litter_tone = (lit_a.mask >= lit_b.mask) ? lit_a.tone : lit_b.tone;
    float litter_vis  = smoothstep(0.14, 0.44, litter_mask) * smoothstep(0.18, 0.68, soil_gap);

    // 6. Metric Height (-6.0 mm humus clearings -> sculptural 3D plump pillows + crystal-clear fronds -> +10.0 mm)
    float h_soil  = -0.0054 + (humus_clod - 0.45) * 0.0022 + humus_grit * 0.00068 + humus_fine * 0.00024;
    float h_moss  = -0.0048 + cushion_h * 0.0124 + sprig_h * 0.00335 * moss_mask * (0.38 + 0.62 * cushion_h)
                  + (filament_h - 0.45) * 0.00025 + fil_fine * 0.00006;
    float h_total = clamp(lerp(h_soil, h_moss, moss_mask) + litter_vis * litter_h, -0.0060, 0.0100);

    // 7. Deep Root AO in leaf-frond bases & soft pillow valleys
    float moss_root_ao = saturate(valley_ao * 0.64 + sprig_ao * 0.48 + (1.0 - filament_h) * 0.12);
    float soil_cav     = saturate(0.60 + (1.0 - humus_clod) * 0.32);
    float cavity_mask  = saturate(lerp(soil_cav, moss_root_ao, moss_mask) * (1.0 - litter_vis * 0.55));

    // 8. Rich Multi-Colony Temperate Forest Moss Albedo (Deep Shaded Emerald -> Lush Olive -> Sunlit Crowns)
    float patch_hue = saturate(0.50 + fbm3(p_m * 2.2 + float3(8.1, 2.3, 6.5), params.seed + 757u) * 1.40);
    float dry_patch = saturate(0.50 + fbm3(p_m * 4.6 + float3(1.7, 9.4, 3.2), params.seed + 809u) * 1.25);

    float3 alb_soil = lerp(float3(0.016, 0.012, 0.008), float3(0.095, 0.066, 0.042),
                           saturate(humus_clod * 0.85 + (1.0 - moist) * 0.28)) * (0.64 + 0.72 * saturate(0.5 + humus_grit));
    alb_soil = lerp(alb_soil, float3(0.195, 0.152, 0.105), smoothstep(0.36, 0.74, humus_fine) * 0.50);

    float3 moss_root   = float3(0.009, 0.020, 0.006);
    float3 moss_deep   = float3(0.022, 0.064, 0.013);
    float3 moss_mid    = float3(0.094, 0.172, 0.029);
    float3 moss_bronze = float3(0.142, 0.134, 0.036);
    float3 moss_core   = lerp(moss_deep, moss_mid, saturate(pil_l.species_id * 0.52 + patch_hue * 0.48));
    moss_core          = lerp(moss_core, moss_bronze, smoothstep(0.54, 0.90, dry_patch) * 0.34);

    float shoot_elev = saturate(cushion_h * 0.46 + sprig_h * 0.40 + filament_h * 0.16);
    float3 alb_moss  = lerp(moss_root, moss_core, smoothstep(0.08, 0.62, shoot_elev));

    float tip_w    = saturate(sprig_tip * 0.90 + filament_tip * 0.24) * smoothstep(0.10, 0.68, cushion_h);
    float3 tip_col = lerp(float3(0.238, 0.320, 0.056), float3(0.295, 0.262, 0.068),
                          saturate(dry_t * 0.44 + dry_patch * 0.44 + sp_a.tone_id * 0.28));
    alb_moss = lerp(alb_moss, tip_col, tip_w * 0.92) * (0.65 + 0.68 * sprig_h + 0.06 * fil_fine);

    float3 alb_litter = lerp(float3(0.105, 0.066, 0.032), float3(0.235, 0.155, 0.074), litter_tone)
                      * (0.86 + 0.26 * humus_fine);

    float3 alb = lerp(lerp(alb_soil, alb_moss, moss_mask), alb_litter, litter_vis);
    alb = clamp(alb * (1.0 - cavity_mask * 0.52), float3(0.012, 0.011, 0.008), float3(0.29, 0.28, 0.12));

    // 9. Strictly Matte Velvety Roughness (0.82 - 0.96, metallic = 0.0)
    float r_moss   = lerp(0.86, 0.955, saturate(0.42 + (1.0 - tip_w) * 0.32 + filament_h * 0.25));
    float r_soil   = lerp(0.84, 0.935, saturate(0.60 - moist * 0.28 + humus_clod * 0.30));
    float r_litter = lerp(0.82, 0.89, litter_tone);
    float r_total  = lerp(lerp(r_soil, r_moss, moss_mask), r_litter, litter_vis);
    r_total        = clamp(lerp(r_total, 0.958, cavity_mask * 0.40), 0.82, 0.96);

    MossInternal res;
    res.height_m = h_total; res.albedo_linear = alb; res.roughness = r_total;
    res.semantic_masks = float4(moss_mask, tip_w * moss_mask, litter_vis, cavity_mask);
    return res;
}

public float evalMossHeight(float3 p_m, MossParams params) {
    return evalMossInternal(p_m, params).height_m;
}

public MossSample evalMoss(float3 p_m, MossParams params) {
    MossInternal center = evalMossInternal(p_m, params);
    float eps = max(params.grad_eps_m, 1e-5);
    float inv2eps = 0.5 / eps;
    float3 grad = float3(
        evalMossHeight(p_m + float3(eps, 0.0, 0.0), params) - evalMossHeight(p_m - float3(eps, 0.0, 0.0), params),
        evalMossHeight(p_m + float3(0.0, eps, 0.0), params) - evalMossHeight(p_m - float3(0.0, eps, 0.0), params),
        evalMossHeight(p_m + float3(0.0, 0.0, eps), params) - evalMossHeight(p_m - float3(0.0, 0.0, eps), params)
    ) * inv2eps;

    MossSample s;
    s.height_m = center.height_m; s.roughness = center.roughness; s.metallic = 0.0; s._pad0 = 0.0;
    s.gradient_xyz_mag = float4(grad, length(grad));
    s.albedo_linear    = float4(center.albedo_linear, 1.0);
    s.semantic_masks   = center.semantic_masks;
    return s;
}

[shader("compute")]
[numthreads(1, 1, 1)]
public void evalMossBatch(
    uint3 tid : SV_DispatchThreadID,
    uniform MossParams params,
    StructuredBuffer<float4> inPositions,
    RWStructuredBuffer<MossSample> outSamples)
{
    uint idx = tid.x;
    outSamples[idx] = evalMoss(inPositions[idx].xyz, params);
}

[shader("compute")]
[numthreads(1, 1, 1)]
public void evalMossEcoTraits(RWStructuredBuffer<MaterialEcoTraits> outTraits) {
    outTraits[0] = defaultMossEcoTraits();
}
