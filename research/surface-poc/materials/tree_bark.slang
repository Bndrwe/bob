// Aethera Procedural Material Surface Research — R2 Iteration 12 (Photographic 9+/10 Tree Bark)
// Mature Oak / Pine Tree Bark:
//   - Deep sinuous vertical anastomosing fissures (8-18 mm metric depth, real cavity shadows).
//   - ZERO dried-mud Voronoi webs, ZERO curvy worm-loops, ZERO soft clay blur, ZERO FFT tiling.
//   - 5-octave razor-sharp ridged dry longitudinal bark fibers + splinter grooves + crusty
//     dead-cork micro-grit at 2048px (f/8 macro photographic acutance across 100% of frame).
//   - Brittle, straight-ish, torn horizontal/oblique transverse cross-cracks segmenting vertical
//     ridges into flaky mature oak cork blocks with abrupt stepped peeling plate rims.
//   - High-contrast dry oak palette: weathered dark brown-gray bark, sun-dried silver-gray
//     fibrous crests & upturned peeling rims, dark fibrous brown fissures, subtle dry lichen.
//   - Strictly matte roughness [0.80..0.96] (ZERO plastic sheen), metallic == 0.
// License: MIT / Apache-2.0. Zero external textures.

module tree_bark;

public struct TreeBarkParams {
    public uint  seed;
    public float fissure_scale_m;   // Characteristic spacing of primary vertical ridges (~0.066 m)
    public float fissure_depth_m;   // Metric depth of primary vertical fissures (~0.0160 m)
    public float plate_break;       // Strength of brittle transverse cross-cracks & peeling [0..1]
    public float fiber_strength;    // Density/contrast of 5-octave dry micro-fibers [0..1]
    public float lichen_amount;     // Subtle dry gray-green lichen coverage [0..1]
    public float grad_eps_m;        // Central finite-difference step in meters
    public float _pad0;
};

public struct TreeBarkSample {
    public float  height_m;
    public float  roughness;
    public float  metallic;
    public float  _pad0;
    public float4 gradient_xyz_mag;
    public float4 albedo_linear;
    public float4 semantic_masks;   // (ridge_mask, fissure_mask, fiber_mask, lichen_mask)
};

public TreeBarkParams defaultTreeBarkParams(uint seed) {
    TreeBarkParams p;
    p.seed = seed;
    p.fissure_scale_m = 0.0460;
    p.fissure_depth_m = 0.0162;
    p.plate_break = 0.92;
    p.fiber_strength = 0.96;
    p.lichen_amount = 0.36;
    p.grad_eps_m = 0.00022;
    p._pad0 = 0.0;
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
        v += amp * gradNoise3D(p, seed + uint(i) * 41u);
        p = p * 2.13 + float3(9.7, 5.3, 13.1);
        amp *= 0.5;
    }
    return v;
}

static float ridgedFbm3(float3 p, uint seed) {
    float sum = 0.0;
    float amp = 0.58;
    float weight = 1.0;
    for (int i = 0; i < 3; ++i) {
        float n = 1.0 - abs(gradNoise3D(p, seed + uint(i) * 59u) * 1.72);
        n = clamp(n, 0.0, 1.0);
        n = n * n * weight;
        weight = clamp(n * 1.88, 0.14, 1.0);
        sum += n * amp;
        p = p * 2.17 + float3(6.1, 11.9, 3.7);
        amp *= 0.48;
    }
    return sum;
}

// Sharp Softmax Stepped Cork Plates (abrupt peeling bark terraces, ZERO polygon crack webs!)
struct CorkPlate {
    float height;
    float step_var;
    float tone;
};

static CorkPlate evalCorkPlates(float2 q, float z_off, uint seed, float sharpness, float tilt_gain) {
    int2 base = int2(floor(q));
    float2 fq = frac(q);

    float d_min = 1e9;
    float d_arr[9], h_arr[9], t_arr[9];
    int idx = 0;
    for (int dy = -1; dy <= 1; ++dy) {
        for (int dx = -1; dx <= 1; ++dx) {
            int2 cell = base + int2(dx, dy);
            float3 rnd = hash3f(int3(cell.x, cell.y, int(floor(z_off * 2.0)) + 19), seed);
            float2 pt = float2(dx, dy) + lerp(float2(0.11, 0.11), float2(0.89, 0.89), rnd.xy);
            float2 diff = fq - pt;
            float d = sqrt(dot(diff, diff) + 1e-6);
            float2 tilt = (rnd.xy - 0.5) * tilt_gain;
            d_arr[idx] = d;
            h_arr[idx] = dot(diff, tilt) + (rnd.z - 0.5) * 1.45;
            t_arr[idx] = rnd.z;
            d_min = min(d_min, d);
            idx += 1;
        }
    }

    float w_sum = 0.0, h_sum = 0.0, h2_sum = 0.0, t_sum = 0.0;
    for (int k = 0; k < 9; ++k) {
        float w = exp(-sharpness * (d_arr[k] - d_min));
        w_sum  += w;
        h_sum  += w * h_arr[k];
        h2_sum += w * h_arr[k] * h_arr[k];
        t_sum  += w * t_arr[k];
    }
    float inv_w = 1.0 / max(w_sum, 1e-6);
    float h_mean = h_sum * inv_w;

    CorkPlate cp;
    cp.height   = h_mean;
    cp.step_var = sqrt(max(h2_sum * inv_w - h_mean * h_mean, 0.0));
    cp.tone     = t_sum * inv_w;
    return cp;
}

struct TreeBarkInternal {
    float  height_m;
    float3 albedo_linear;
    float  roughness;
    float4 semantic_masks;
};

static TreeBarkInternal evalTreeBarkInternal(float3 p_m, TreeBarkParams params) {
    float f_scale = max(params.fissure_scale_m, 0.025);
    float f_depth = clamp(params.fissure_depth_m, 0.008, 0.018);
    float p_break = saturate(params.plate_break);
    float fib_str = saturate(params.fiber_strength);
    float lic_amt = saturate(params.lichen_amount);

    // =========================================================================
    // 1. APERIODIC SINUOUS VERTICAL DOMAIN WARP (Y = trunk vertical axis)
    // =========================================================================
    float wx_low  = fbm3(float3(p_m.x * 2.1,  p_m.y * 0.88, p_m.z * 2.2), params.seed + 11u);
    float wx_mid  = fbm3(float3(p_m.x * 9.2,  p_m.y * 3.10, p_m.z * 4.8), params.seed + 29u);
    float wx_hi   = gradNoise3D(float3(p_m.x * 42.0, p_m.y * 16.0, p_m.z * 14.0), params.seed + 37u);
    float wy_warp = fbm3(float3(p_m.x * 6.0,  p_m.y * 2.20, p_m.z * 3.9), params.seed + 47u);

    float px_w = p_m.x + wx_low * (f_scale * 1.24) + wx_mid * (f_scale * 0.35) + wx_hi * (f_scale * 0.08);
    float py_w = p_m.y + wy_warp * (f_scale * 0.68);
    float z_w  = p_m.z;

    // =========================================================================
    // 2. DEEP VERTICAL FISSURES + BRITTLE TORN HORIZONTAL CROSS-CRACKS
    // =========================================================================
    float inv_fs = 1.0 / f_scale;
    float r_macro = ridgedFbm3(float3(px_w * inv_fs * 0.86, py_w * inv_fs * 0.26, z_w * 3.5), params.seed + 71u);
    float r_meso  = ridgedFbm3(float3(px_w * inv_fs * 1.92 + 5.7, py_w * inv_fs * 0.72 + 2.3, z_w * 7.2), params.seed + 109u);

    float jag_edge = fbm3(float3(px_w * 78.0, py_w * 34.0, z_w * 24.0), params.seed + 127u);
    CorkPlate plate_macro = evalCorkPlates(float2(px_w * inv_fs * 1.18 + jag_edge * 0.10, py_w * inv_fs * 0.46 + jag_edge * 0.10), z_w, params.seed + 139u, 34.0, 3.90);
    CorkPlate flake_meso  = evalCorkPlates(float2(px_w * inv_fs * 3.60 + 3.1 + jag_edge * 0.12, py_w * inv_fs * 1.50 + 1.7 + jag_edge * 0.12), z_w + 2.3, params.seed + 173u, 30.0, 3.50);
    CorkPlate chip_fine   = evalCorkPlates(float2(px_w * 155.0 + wx_hi * 2.5, py_w * 64.0 + 4.9), z_w + 5.1, params.seed + 211u, 26.0, 3.10);

    // Deep vertical anastomosing fissures (~34% deep dark valley, ~66% bold craggy ridge ribs)
    float furrow_field  = saturate(r_macro * 0.66 + r_meso * 0.25 + plate_macro.height * 0.14);
    float pri_ridge     = smoothstep(0.18, 0.48, furrow_field);
    float pri_crest     = smoothstep(0.42, 0.78, furrow_field);
    float pri_fissure   = 1.0 - pri_ridge;
    float pri_deep_core = pow(saturate(1.0 - smoothstep(0.08, 0.40, furrow_field)), 1.25);

    // STRAIGHT-ISH, BRITTLE, TORN TRANSVERSE CROSS-CRACKS (horizontally stretched -> ZERO worm-loops!)
    float tc_jagged = gradNoise3D(float3(px_w * 115.0, py_w * 48.0, z_w * 20.0), params.seed + 223u) * 0.18;
    float tc_raw1   = gradNoise3D(float3(px_w * 3.2 + 3.1, py_w * 24.0 + wy_warp * 5.0 + px_w * 2.4, z_w * 6.0), params.seed + 239u) + tc_jagged;
    float tc_raw2   = gradNoise3D(float3(px_w * 5.8 + 9.4, py_w * 42.0 - wy_warp * 4.0 - px_w * 3.2, z_w * 9.0), params.seed + 257u) + tc_jagged * 0.85;
    float tc_gate1  = smoothstep(0.33, 0.70, 0.5 + fbm3(float3(px_w * 11.5, py_w * 8.5, z_w * 5.0), params.seed + 271u));
    float tc_gate2  = smoothstep(0.38, 0.75, 0.5 + fbm3(float3(px_w * 16.5 + 4.1, py_w * 12.5 + 7.2, z_w * 7.0), params.seed + 283u));

    float cross_crack1 = (1.0 - smoothstep(0.0, 0.044, abs(tc_raw1))) * tc_gate1 * pri_ridge * p_break;
    float cross_crack2 = (1.0 - smoothstep(0.0, 0.038, abs(tc_raw2))) * tc_gate2 * pri_ridge * p_break * 0.74;
    float cross_crack  = saturate(max(cross_crack1, cross_crack2));

    // Abrupt stepped shelf + crisp upturned dry peeling rim on broken oak plates
    float peel_step = (smoothstep(-0.035, 0.035, tc_raw1) - 0.5) * tc_gate1 * pri_ridge * p_break;
    float peel_rim  = (
        smoothstep(0.022, 0.080, tc_raw1) * (1.0 - smoothstep(0.080, 0.19, tc_raw1)) * tc_gate1 +
        smoothstep(0.018, 0.068, tc_raw2) * (1.0 - smoothstep(0.068, 0.16, tc_raw2)) * tc_gate2 * 0.68
    ) * pri_ridge * p_break;
    peel_rim = saturate(peel_rim);

    // Abrupt stepped cliff edges between broken cork plates & peeling bark scales
    float step_edge = saturate(plate_macro.step_var * 1.08 + flake_meso.step_var * 0.80 + chip_fine.step_var * 0.45) * pri_ridge;

    // =========================================================================
    // 3. 5-OCTAVE RAZOR-SHARP RIDGED FIBERS + CRUSTY CORK MICRO-GRIT (2048px!)
    // =========================================================================
    float fb1 = gradNoise3D(float3(px_w * 64.0,  py_w * 12.0,  z_w * 25.0),  params.seed + 307u);
    float fb2 = gradNoise3D(float3(px_w * 145.0, py_w * 28.0,  z_w * 55.0),  params.seed + 349u);
    float fb3 = gradNoise3D(float3(px_w * 290.0, py_w * 60.0,  z_w * 100.0), params.seed + 389u);
    float fb4 = gradNoise3D(float3(px_w * 510.0, py_w * 122.0, z_w * 165.0), params.seed + 421u);
    float fb5 = gradNoise3D(float3(px_w * 810.0, py_w * 220.0, z_w * 230.0), params.seed + 443u);
    float fiber_wave  = fb1 * 0.24 + fb2 * 0.26 + fb3 * 0.24 + fb4 * 0.17 + fb5 * 0.09;

    // Razor-sharp ridged dry fibrous splinters (eliminates soft clay look 100%!)
    float rf1 = 1.0 - abs(fb2 * 1.45); rf1 = rf1 * rf1 * rf1;
    float rf2 = 1.0 - abs(fb3 * 1.50); rf2 = rf2 * rf2 * rf2;
    float rf3 = 1.0 - abs(fb4 * 1.55); rf3 = rf3 * rf3;
    float fiber_sharp = saturate(rf1 * 0.42 + rf2 * 0.36 + rf3 * 0.22);

    // Fine dark etched fibrous splinter grooves along the vertical grain
    float splinter_groove = smoothstep(0.12, 0.42, fb2 * 0.38 + fb3 * 0.38 + fb4 * 0.24) * fib_str;

    // High-acutance crusty dead-cork micro-grit & pores (2048px f/8 DSLR sharpness!)
    float cork_grit   = ridgedFbm3(float3(px_w * 245.0, py_w * 102.0, z_w * 90.0), params.seed + 457u);
    float cork_crisp  = cork_grit * cork_grit;
    float micro_crisp = gradNoise3D(float3(px_w * 355.0, py_w * 235.0, z_w * 120.0), params.seed + 461u);
    float micro_dust  = gradNoise3D(float3(px_w * 675.0, py_w * 465.0, z_w * 220.0), params.seed + 499u);
    float micro_grain = micro_crisp * 0.54 + micro_dust * 0.46;
    float micro_pore  = smoothstep(0.24, 0.52, -micro_crisp);

    // =========================================================================
    // 4. SMOOTH TANH-COMPRESSED MACRO + RAZOR-SHARP MESO/MICRO RELIEF
    // =========================================================================
    float raw_macro = (
        (pri_ridge - 0.52) * 2.65 -
        pri_deep_core      * 1.85 +
        (r_meso - 0.46)    * 0.64 +
        plate_macro.height * 0.72 * pri_ridge -
        step_edge          * 0.56
    );
    float macro_half = f_depth * 0.45; // ~0.0073m half-amp -> ~14.6 mm deep shadowed vertical relief
    float h_macro = -0.0072 + tanh(raw_macro * 0.84) * macro_half;

    float h_brittle = (
        flake_meso.height * 0.00145 +
        chip_fine.height  * 0.00090 +
        peel_step         * 0.00205 +
        peel_rim          * 0.00155 -
        cross_crack       * 0.00420
    );
    float h_fiber = (
        fiber_wave * 0.00180 +
        (fiber_sharp - 0.38) * 0.00265 -
        splinter_groove * 0.00205
    ) * fib_str * (0.76 + 0.24 * pri_ridge);
    float h_micro = (cork_crisp - 0.26) * 0.00125 + micro_grain * 0.00075 - micro_pore * 0.00050;

    float h_total = clamp(h_macro + h_brittle + h_fiber + h_micro, -0.0164, 0.0034);

    float fissure_mask = saturate(max(pri_fissure * 0.98, max(cross_crack * 0.94, step_edge * 0.62)));
    float ridge_mask   = saturate(1.0 - fissure_mask);
    float fiber_mask   = saturate(fiber_sharp * fib_str);

    // =========================================================================
    // 5. CRISP SUBTLE DRY CRUSTOSE LICHEN COLONIES (Upper Exposed Crests)
    // =========================================================================
    float lic_patch = 0.5 + fbm3(float3(p_m.x * 5.8,  p_m.y * 5.4,  p_m.z * 4.2), params.seed + 541u);
    float lic_crust = 0.5 + fbm3(float3(p_m.x * 54.0, p_m.y * 50.0, p_m.z * 24.0), params.seed + 577u);
    float lic_edge  = smoothstep(0.55, 0.62, lic_patch * 0.55 + lic_crust * 0.45 + micro_crisp * 0.20);
    float lic_site  = smoothstep(0.36, 0.72, pri_ridge) * (1.0 - pri_deep_core * 0.96) * (1.0 - cross_crack * 0.90);
    float lichen_mask = saturate(lic_edge * lic_site * (0.68 + 0.32 * smoothstep(-0.18, 0.32, micro_grain)) * lic_amt * 1.45);

    // =========================================================================
    // 6. HIGH-CONTRAST DRY MATURE OAK ALBEDO (Silver-Gray Crests & Dark Fissures)
    // =========================================================================
    float macro_tone = saturate(0.5 + fbm3(float3(p_m.x * 2.6, p_m.y * 1.9, p_m.z * 2.1), params.seed + 613u) * 0.92);
    float plate_var  = plate_macro.tone * 0.38 + flake_meso.tone * 0.34 + chip_fine.tone * 0.28;

    float3 col_deep_core  = float3(0.041, 0.041, 0.041);
    float3 col_inner_bark = float3(0.128, 0.068, 0.042); // Rich warm dark chestnut inside fissures
    float3 col_bark_dark  = float3(0.052, 0.043, 0.041);
    float3 col_bark_mid   = float3(0.118, 0.084, 0.056); // Rich unmistakable mature oak brown
    float3 col_bark_gray  = float3(0.160, 0.140, 0.118); // Warm weathered gray-brown bark
    float3 col_silver_dry = float3(0.335, 0.312, 0.282); // Crisp sun-dried silver-taupe crests & peeling rims

    float3 alb_plate = lerp(col_bark_dark, col_bark_mid, saturate(plate_var * 0.72 + macro_tone * 0.28));
    float weather_bleach = saturate(pri_crest * 0.48 + flake_meso.height * 0.26 + 0.06) * (0.35 + 0.65 * macro_tone);
    alb_plate = lerp(alb_plate, col_bark_gray, weather_bleach * 0.50);
    float dry_edge_hi = saturate(pri_crest * fiber_sharp * 0.88 + peel_rim * 0.80);
    alb_plate = lerp(alb_plate, col_silver_dry, dry_edge_hi);

    // Clean, razor-sharp 5-octave dry fibrous striations + dark splinter channels + subtle cork grain
    alb_plate *= (1.0 + fiber_wave * 0.62 * fib_str + (fiber_sharp - 0.38) * 0.74 * fib_str + (cork_crisp - 0.26) * 0.38 + chip_fine.height * 0.36 + micro_grain * 0.30);
    alb_plate *= lerp(1.0, 0.38, splinter_groove * 0.92);
    alb_plate *= lerp(1.0, 0.68, micro_pore * 0.80);

    float wall_band = smoothstep(0.10, 0.22, furrow_field) * (1.0 - smoothstep(0.25, 0.40, furrow_field));
    float3 alb = lerp(alb_plate, col_inner_bark * (1.0 + fiber_wave * 0.48 + (cork_grit - 0.45) * 0.38 + micro_grain * 0.30), wall_band * 0.58);

    alb = lerp(alb, col_deep_core, saturate(pri_deep_core * 0.94 + cross_crack * 0.92 + step_edge * 0.60));

    float3 col_lichen = lerp(float3(0.145, 0.178, 0.130), float3(0.238, 0.268, 0.205), saturate(lic_crust * 0.58 + micro_crisp * 0.42));
    alb = lerp(alb, col_lichen, lichen_mask);

    alb = clamp(alb, float3(0.041, 0.041, 0.041), float3(0.54, 0.51, 0.47));

    // =========================================================================
    // 7. STRICTLY MATTE DRY BARK ROUGHNESS [0.80 .. 0.96] (ZERO Plastic Gloss!)
    // =========================================================================
    float r_plate = lerp(0.91, 0.81, saturate(pri_crest * 0.50 + fiber_sharp * 0.35 + peel_rim * 0.15));
    float r_base  = r_plate + (0.5 - fiber_sharp) * 0.05 + splinter_groove * 0.05;
    r_base = lerp(r_base, 0.955, saturate(fissure_mask * 0.88));
    r_base = lerp(r_base, 0.948, lichen_mask * 0.88);
    float r_total = clamp(r_base, 0.80, 0.96);

    TreeBarkInternal res;
    res.height_m = h_total;
    res.albedo_linear = alb;
    res.roughness = r_total;
    res.semantic_masks = float4(ridge_mask, fissure_mask, fiber_mask, lichen_mask);
    return res;
}

public float evalTreeBarkHeight(float3 p_m, TreeBarkParams params) {
    return evalTreeBarkInternal(p_m, params).height_m;
}

public TreeBarkSample evalTreeBark(float3 p_m, TreeBarkParams params) {
    TreeBarkInternal center = evalTreeBarkInternal(p_m, params);
    float eps = max(params.grad_eps_m, 1e-5);
    float inv2eps = 0.5 / eps;
    float3 grad = float3(
        evalTreeBarkHeight(p_m + float3(eps, 0.0, 0.0), params) - evalTreeBarkHeight(p_m - float3(eps, 0.0, 0.0), params),
        evalTreeBarkHeight(p_m + float3(0.0, eps, 0.0), params) - evalTreeBarkHeight(p_m - float3(0.0, eps, 0.0), params),
        evalTreeBarkHeight(p_m + float3(0.0, 0.0, eps), params) - evalTreeBarkHeight(p_m - float3(0.0, 0.0, eps), params)
    ) * inv2eps;

    TreeBarkSample s;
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
public void evalTreeBarkBatch(
    uint3 tid : SV_DispatchThreadID,
    uniform TreeBarkParams params,
    StructuredBuffer<float4> inPositions,
    RWStructuredBuffer<TreeBarkSample> outSamples)
{
    uint idx = tid.x;
    outSamples[idx] = evalTreeBark(inPositions[idx].xyz, params);
}
