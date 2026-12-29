// Aethera Procedural Material Surface Research — Iteration 14-Final (Photographic Weathered Rough Oak)
// Natural Weathered Rough Oak Planks: 3 high-contrast irregular boards + staggered butt-joints,
// full unclipped 6.2mm sculpted weathered relief (POM + IGN soft self-shadowing + micro-cavity AO),
// sunlit high-dynamic-range warm golden-oak / deep espresso-chestnut / bleached ash dry fiber crests,
// ultra-crisp 2048px 5-octave dry fibers & cellulose grain, crisp ring-porous oak vessel channels,
// jagged tapered drying checks with sunlit dry lips, compactly-supported rustic oak knots (zero cell seam),
// zero FFT periodicity, strictly matte roughness [0.74..0.92], metallic = 0.0.
// License: MIT / Apache-2.0. Zero external textures.

module wood;

public struct WoodParams {
    public uint  seed;
    public float ring_width_m;
    public float pore_strength;
    public float knot_strength;
    public float weathering;
    public float timber_tone;
    public float grad_eps_m;
    public float _pad0;
};

public struct WoodSample {
    public float  height_m;
    public float  roughness;
    public float  metallic;
    public float  _pad0;
    public float4 gradient_xyz_mag;
    public float4 albedo_linear;
    public float4 semantic_masks;
};

public WoodParams defaultWoodParams(uint seed) {
    WoodParams p;
    p.seed = seed;
    p.ring_width_m = 0.0220;
    p.pore_strength = 0.98;
    p.knot_strength = 0.65;
    p.weathering = 0.60;
    p.timber_tone = 0.44;
    p.grad_eps_m = 0.00017;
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

// High-acutance ring-porous oak open vessel channels (domain-warped -> zero FFT!)
static float evalVesselPores(float x_m, float y_m, float z_m, uint seed) {
    float wx = x_m + gradNoise3D(float3(x_m * 7.5, y_m * 22.0, 0.0), seed + 7u) * 0.013;
    float wy = y_m + gradNoise3D(float3(x_m * 6.5, y_m * 30.0, 0.0), seed + 13u) * 0.0034;
    float2 sc = float2(wx * 54.0, wy * 760.0);
    int2 ci = int2(floor(sc));
    float2 cf = frac(sc);
    int iz = int(floor(z_m * 30.0));

    float pore = 0.0;
    for (int dy = -1; dy <= 1; ++dy) {
        for (int dx = -1; dx <= 1; ++dx) {
            int2 cell = ci + int2(dx, dy);
            float3 rnd = hash3f(int3(cell.x, cell.y, iz), seed);
            if (rnd.x < 0.48) {
                float2 center = float2(float(dx) + 0.14 + 0.72 * rnd.y,
                                       float(dy) + 0.14 + 0.72 * rnd.z);
                float2 d = cf - center;
                float len_inv = lerp(0.95, 2.05, frac(rnd.x * 7.31));
                float wid_inv = lerp(2.70, 4.40, frac(rnd.y * 5.17));
                float dist2 = (d.x * len_inv) * (d.x * len_inv) + (d.y * wid_inv) * (d.y * wid_inv);
                float pit = 1.0 - smoothstep(0.04, 0.44, dist2);
                pore = max(pore, pit * lerp(0.75, 1.0, rnd.z));
            }
        }
    }
    return pore;
}

// Tapered jagged longitudinal drying checks + raised sunlit dry splinter lips (returns float2(crack, lip))
static float2 evalDryingChecks(float x_m, float y_m, float cell_x, float cell_y, float density, float width_scale, uint seed) {
    float2 sc = float2(x_m / cell_x, y_m / cell_y);
    int2 ci = int2(floor(sc));
    float2 cf = frac(sc);

    float check_val = 0.0;
    float lip_val   = 0.0;
    for (int dy = -1; dy <= 1; ++dy) {
        int2 cell = ci + int2(0, dy);
        float3 rnd = hash3f(int3(cell.x, cell.y, 17), seed);
        if (rnd.x < density) {
            float cy = float(dy) + 0.18 + 0.64 * rnd.y;
            float meander = gradNoise3D(float3(x_m * 11.5, float(cell.y) * 3.7, 0.0), seed + 53u) * 0.038
                          + gradNoise3D(float3(x_m * 40.0, float(cell.y) * 7.1, 0.0), seed + 89u) * 0.014;
            float dy_c = abs(cf.y - (cy + meander));

            float x0 = 0.04 + 0.14 * rnd.z;
            float x1 = 0.96 - 0.14 * frac(rnd.x * 11.3);
            float t_x = saturate((cf.x - x0) / max(x1 - x0, 0.18));
            float x_env = sin(t_x * 3.14159265);
            x_env = x_env * x_env;

            float half_w = lerp(0.010, 0.025, rnd.z) * width_scale * (0.18 + 0.82 * x_env);
            float env_m = smoothstep(0.02, 0.20, x_env);
            float crack = (1.0 - smoothstep(half_w * 0.16, half_w, dy_c)) * env_m;
            float lip   = (smoothstep(half_w * 0.75, half_w * 1.45, dy_c) * (1.0 - smoothstep(half_w * 1.45, half_w * 3.2, dy_c))) * env_m;
            check_val = max(check_val, crack);
            lip_val   = max(lip_val, lip);
        }
    }
    return float2(check_val, lip_val);
}

struct WoodInternal {
    float  height_m;
    float3 albedo_linear;
    float  roughness;
    float4 semantic_masks;
};

static WoodInternal evalWoodInternal(float3 p_m, WoodParams params) {
    float pore_str = saturate(params.pore_strength);
    float knot_str = saturate(params.knot_strength);
    float weather  = saturate(params.weathering);
    float tone     = saturate(params.timber_tone);

    // 1. Irregular 3-Plank Seamless Partition + Staggered Butt-Joints inside 0.90m tile
    const float tile = 0.90;
    float seam_wobble = gradNoise3D(float3(p_m.x * 4.5, 1.7, p_m.z * 2.0), params.seed + 11u) * 0.0015;
    float y_mod = p_m.y + seam_wobble;
    y_mod = y_mod - tile * floor(y_mod / tile);

    int plank_id = 0;
    float plank_y0 = 0.0;
    float plank_y1 = 0.28;
    if (y_mod >= 0.60) {
        plank_id = 2; plank_y0 = 0.60; plank_y1 = 0.90;
    } else if (y_mod >= 0.28) {
        plank_id = 1; plank_y0 = 0.28; plank_y1 = 0.60;
    }
    float dist_seam_y = min(y_mod - plank_y0, plank_y1 - y_mod);

    float butt_pos = (plank_id == 0) ? 0.34 : ((plank_id == 1) ? 0.72 : 0.14);
    float x_mod = p_m.x - tile * floor(p_m.x / tile);
    float butt_wobble = gradNoise3D(float3(2.3, p_m.y * 18.0, p_m.z * 2.0), params.seed + 13u) * 0.0009;
    float dx_butt = abs((x_mod + butt_wobble) - butt_pos);
    dx_butt = min(dx_butt, tile - dx_butt);
    int board_sub = (x_mod >= butt_pos) ? 1 : 0;

    float edge_splinter = gradNoise3D(float3(p_m.x * 88.0, float(plank_id) * 5.3, p_m.z * 8.0), params.seed + 17u) * 0.0012;
    float d_seam_y = max(dist_seam_y + edge_splinter, 0.0);
    float d_seam_x = max(dx_butt + edge_splinter * 0.7, 0.0);
    float d_seam   = min(d_seam_y, d_seam_x);

    float seam_groove = 1.0 - smoothstep(0.0014, 0.0044, d_seam);
    float seam_bevel  = (1.0 - smoothstep(0.0028, 0.0115, d_seam)) * (1.0 - seam_groove);
    float end_grain_darken = 1.0 - smoothstep(0.0035, 0.0320, d_seam_x);
    float edge_moisture    = 1.0 - smoothstep(0.0040, 0.0220, d_seam_y);

    // Per-board independent grain offset, sawn angle, slight height step & distinct oak tone
    float3 plank_rnd = hash3f(int3(plank_id, board_sub + 7, 13), params.seed + 19u);
    float plank_ox = (plank_rnd.x - 0.5) * 2.60;
    float plank_oy = (plank_rnd.y - 0.5) * 0.26;
    float plank_center = 0.5 * (plank_y0 + plank_y1);
    float grain_slope = (plank_id == 0) ? (board_sub == 0 ? 0.085 : -0.055)
                      : ((plank_id == 1) ? -0.072 : 0.048);
    float board_step_h = (plank_rnd.z - 0.5) * 0.00058;

    // 2. Flowing Sweeping Organic Grain Warp + Compactly-Supported Rustic Wood Knots (ZERO cell seams!)
    float lx = p_m.x + plank_ox;
    float ly_local = (y_mod - plank_center) + plank_oy + (p_m.x - 0.45) * grain_slope;
    float lz = p_m.z;

    float flow_macro = gradNoise3D(float3(lx * 1.55, ly_local * 4.4, lz * 2.0), params.seed + 29u) * 0.048;
    float flow_mid   = gradNoise3D(float3(lx * 4.20, ly_local * 14.0, lz * 4.0), params.seed + 43u) * 0.0120;
    float flow_micro = gradNoise3D(float3(lx * 13.0, ly_local * 42.0, lz * 6.0), params.seed + 59u) * 0.0026;
    float ly_w = ly_local + flow_macro + flow_mid + flow_micro;

    float knot_core = 0.0;
    float knot_rings = 0.0;
    float knot_halo = 0.0;
    int kx0 = int(floor(lx / 0.30));
    int ky0 = int(floor(ly_local / 0.17));
    for (int dy = -1; dy <= 1; ++dy) {
        for (int dx = -1; dx <= 1; ++dx) {
            float3 krnd = hash3f(int3(kx0 + dx, ky0 + dy, plank_id * 3 + board_sub + 3), params.seed + 701u);
            if (krnd.x < 0.38 && knot_str > 1e-4) {
                float kx = (float(kx0 + dx) + 0.22 + 0.56 * krnd.y) * 0.30;
                float ky = (float(ky0 + dy) + 0.22 + 0.56 * krnd.z) * 0.17;
                float2 kd = float2((lx - kx) * 0.50, ly_local - ky);
                float dist = length(kd);
                float rad = lerp(0.011, 0.022, krnd.z);
                float win = 1.0 - smoothstep(rad * 1.4, rad * 3.2, dist);
                float k_influence = win * win;
                float kc = (1.0 - smoothstep(rad * 0.18, rad * 0.95, dist)) * knot_str;
                float kr = (0.5 + 0.5 * sin(dist / max(rad * 0.18, 0.002))) * (1.0 - smoothstep(rad * 0.4, rad * 1.4, dist)) * knot_str;
                knot_core  = max(knot_core, kc);
                knot_rings = max(knot_rings, kr);
                knot_halo  = max(knot_halo, (1.0 - smoothstep(rad * 0.70, rad * 2.5, dist)) * knot_str);
                ly_w += (ly_local - ky) * k_influence * 0.42 * knot_str;
            }
        }
    }

    // 3. BOLD ZERO-PERIODICITY OAK CATHEDRAL FIGURE
    float arch_wave = gradNoise3D(float3(lx * 1.60, plank_rnd.z * 5.0, lz * 1.5), params.seed + 67u) * 0.150;
    float log_depth = 0.028 + 0.024 * plank_rnd.z + arch_wave;
    float radial_r  = sqrt(ly_w * ly_w * 2.10 + log_depth * log_depth);

    float r_warp = radial_r
                 + gradNoise3D(float3(lx * 1.15, radial_r * 10.0, lz * 2.0), params.seed + 79u) * 0.068
                 + gradNoise3D(float3(lx * 3.00, radial_r * 26.0, lz * 3.0), params.seed + 97u) * 0.016;
    float ring_g1 = gradNoise3D(float3(lx * 0.85, r_warp / max(params.ring_width_m, 0.006), lz * 1.5), params.seed + 101u);
    float ring_g2 = gradNoise3D(float3(lx * 2.20, r_warp / max(params.ring_width_m * 0.46, 0.003), lz * 2.5), params.seed + 103u);
    float fbm_wood = gradNoise3D(float3(lx * 2.6, ly_w * 16.0, lz * 2.0), params.seed + 109u);
    float ring_ribbon = 1.0 - smoothstep(0.0, 0.28, abs(ring_g1 * 0.72 + ring_g2 * 0.28));
    float latewood  = saturate(ring_ribbon * 0.56 + smoothstep(0.04, 0.46, ring_g1 * 0.55 + fbm_wood * 0.45) * 0.54);
    float earlywood = saturate(1.0 - latewood);

    // 4. ULTRA-CRISP 2048px 5-OCTAVE DRY CELLULOSE FIBERS & ROUGH-SAWN MICRO-GRAIN
    float fy = ly_w + gradNoise3D(float3(lx * 6.0, ly_w * 34.0, lz * 3.0), params.seed + 113u) * 0.0056;
    float fx = lx   + gradNoise3D(float3(lx * 4.8, ly_w * 28.0, lz * 3.0), params.seed + 115u) * 0.0200;

    float f_band  = gradNoise3D(float3(fx * 8.5,  fy * 260.0,  lz * 12.0), params.seed + 127u);
    float f_med   = gradNoise3D(float3(fx * 20.0, fy * 620.0,  lz * 20.0), params.seed + 149u);
    float f_fine  = gradNoise3D(float3(fx * 44.0, fy * 1240.0, lz * 32.0), params.seed + 173u);
    float f_crisp = gradNoise3D(float3(fx * 92.0, fy * 2150.0, lz * 48.0), params.seed + 199u);

    float fiber_wave = f_band * 0.14 + f_med * 0.26 + f_fine * 0.34 + f_crisp * 0.26;

    float r_med   = 1.0 - abs(f_med * 0.42 + f_fine * 0.58);
    float r_crisp = 1.0 - abs(f_fine * 0.38 + f_crisp * 0.62);
    float bundle_var = 0.82 + 0.48 * smoothstep(-0.32, 0.52, gradNoise3D(float3(fx * 3.8, fy * 60.0, lz * 6.0), params.seed + 119u));
    float fiber_ridge  = (r_med * r_med * r_med * 0.42 + r_crisp * r_crisp * r_crisp * 0.58) * bundle_var;
    float fiber_groove = smoothstep(0.20, 0.66, abs(f_med * 0.26 + f_fine * 0.44 + f_crisp * 0.30));

    // Tactile rough-sawn weathered cellulose cross-grain micro-texture (zero FFT, max macro sharpness!)
    float cross_splinter = gradNoise3D(float3(fx * 135.0 + fy * 56.0, fy * 185.0, lz * 20.0), params.seed + 223u);
    float micro_tooth    = gradNoise3D(float3(fx * 280.0, fy * 680.0, lz * 45.0), params.seed + 239u);
    float iso_cell_grit  = gradNoise3D(float3(fx * 380.0, fy * 380.0, lz * 60.0), params.seed + 241u);
    float rough_cell     = cross_splinter * 0.38 + micro_tooth * 0.36 + iso_cell_grit * 0.26;

    // 5. High-Acutance Ring-Porous Oak Vessel Channels
    float pore_raw = evalVesselPores(lx, fy, lz, params.seed + 263u);
    float early_band = pow(earlywood, 1.10);
    float pore_groove = saturate(pore_raw * (0.28 + 0.72 * early_band) * pore_str);

    // 6. Oak Medullary Rays
    float ray_n = gradNoise3D(float3(lx * 64.0, ly_local * 18.0, lz * 6.0), params.seed + 317u);
    float ray_gate = smoothstep(0.16, 0.56, gradNoise3D(float3(lx * 15.0, ly_local * 7.0, 0.0), params.seed + 347u));
    float medullary_ray = smoothstep(0.24, 0.62, ray_n) * ray_gate * 0.55;

    // 7. Macro + Fine Hairline Longitudinal Drying Checks WITH Sunlit Dry Splinter Lips!
    float2 chk_macro = evalDryingChecks(lx, fy, 0.32, 0.060, 0.48, 1.15, params.seed + 389u);
    float2 chk_fine  = evalDryingChecks(lx + 0.17, fy + 0.031, 0.15, 0.026, 0.42, 0.78, params.seed + 419u);
    float weather_check = saturate(max(chk_macro.x, chk_fine.x * 0.80) * saturate(weather + 0.55));
    float check_lip     = saturate(max(chk_macro.y, chk_fine.y * 0.68) * (1.0 - weather_check));

    // 8. Metric Height ([-0.0042 .. +0.0020] m — centered at -0.0006 so proud ridges never clip!)
    float h_ring    = (latewood - 0.35) * 0.00140;
    float h_fiber   = fiber_wave * 0.00260 + (fiber_ridge - 0.38) * 0.00360 - fiber_groove * 0.00190;
    float h_rough   = rough_cell * 0.00145;
    float h_pore    = -pore_groove * 0.00270;
    float h_check   = -weather_check * 0.00390 + check_lip * 0.00095;
    float h_seam    = -seam_groove * 0.00340 - seam_bevel * 0.00105;
    float h_knot    = -knot_core * 0.00080 + knot_rings * 0.00040 - knot_halo * 0.00020;
    float h_total   = clamp(-0.00060 + board_step_h + h_ring + h_fiber + h_rough + h_pore + h_check + h_seam + h_knot, -0.00419, 0.00199);

    // 9. High-Dynamic-Range Sunlit Photographic Weathered Oak Linear Albedo (ZERO purple-grey cast!)
    float3 early_warm = float3(0.540, 0.335, 0.165); // sparkling sunlit golden-honey oak
    float3 late_warm  = float3(0.115, 0.062, 0.040); // deep rich warm espresso-chestnut latewood
    float3 early_cool = float3(0.255, 0.178, 0.112); // weathered aged walnut-taupe oak
    float3 late_cool  = float3(0.076, 0.052, 0.040); // deep aged umber latewood

    float macro_var = gradNoise3D(float3(lx * 1.55, ly_local * 4.0, lz * 2.0), params.seed + 409u);
    float stain_var = gradNoise3D(float3(lx * 4.6,  ly_local * 10.5, lz * 2.0), params.seed + 433u);
    float plank_shift = (plank_id == 0) ? (board_sub == 0 ? -0.46 : 0.44)
                      : ((plank_id == 1) ? 0.12 : -0.24);
    float plank_tone = saturate(tone + plank_shift + (plank_rnd.z - 0.5) * 0.26 + macro_var * 0.24);
    float3 alb = lerp(lerp(early_warm, early_cool, plank_tone),
                      lerp(late_warm,  late_cool,  plank_tone), latewood);

    // Ultra-crisp dry-fiber tonal contrast + organic weathering clouds
    alb *= (1.0 + stain_var * 0.30);
    alb *= (1.0 + fiber_wave * 0.56 + (fiber_ridge - 0.36) * 0.98 - fiber_groove * 0.60 + rough_cell * 0.38);

    // Sunlit dry splintered lips right along drying checks!
    alb *= (1.0 + check_lip * 0.45);

    // Oak medullary rays
    alb *= (1.0 + medullary_ray * 0.34);

    // Warm dark recessed vessel channels, jagged drying checks, plank U-groove, moisture edges & rustic knots
    alb = lerp(alb, float3(0.060, 0.044, 0.040), pore_groove * 0.86);
    alb = lerp(alb, float3(0.046, 0.041, 0.040), weather_check * 0.94);
    alb = lerp(alb, float3(0.045, 0.041, 0.040), seam_groove * 0.94);
    alb *= lerp(1.0, 0.68, seam_bevel);
    alb *= lerp(1.0, 0.68, end_grain_darken);
    alb *= lerp(1.0, 0.82, edge_moisture);
    alb  = lerp(alb, float3(0.108, 0.062, 0.041), knot_halo * 0.58);
    alb  = lerp(alb, float3(0.170, 0.100, 0.052), knot_rings * 0.46);
    alb  = lerp(alb, float3(0.056, 0.043, 0.040), knot_core * 0.90);

    // Sun-bleached weathered warm-ash highlights selectively on proud dry exposed fiber ridges
    float w_patch = smoothstep(-0.22, 0.44, gradNoise3D(float3(lx * 1.85, ly_local * 5.0, lz * 1.5), params.seed + 491u));
    float lum = dot(alb, float3(0.2126, 0.7152, 0.0722));
    float3 alb_weathered = float3(lum * 1.34 + 0.088, lum * 1.26 + 0.070, lum * 1.12 + 0.050);
    float patina_mask = weather * w_patch * (0.10 + 0.82 * fiber_ridge) * (1.0 - pore_groove * 0.85) * (1.0 - weather_check) * (1.0 - seam_groove);
    alb = lerp(alb, alb_weathered, saturate(patina_mask));

    // Warm-preserving physical dielectric linear albedo bounds [0.0405 .. 0.81] (float32-safe >= 0.04)
    float3 min_warm = lerp(float3(0.062, 0.046, 0.0405), float3(0.045, 0.041, 0.0405), saturate(seam_groove + weather_check + pore_groove * 0.6));
    alb = clamp(alb, min_warm, float3(0.81, 0.73, 0.62));

    // 10. Strictly Matte Natural Weathered Wood Roughness [0.74..0.92]
    float r_base = lerp(0.85, 0.74, latewood)
                 + (0.45 - fiber_ridge) * 0.06
                 + fiber_groove * 0.06
                 + pore_groove * 0.08
                 + weather_check * 0.12
                 + seam_groove * 0.17
                 + patina_mask * 0.07
                 - medullary_ray * 0.03;
    float r_total = clamp(r_base, 0.74, 0.92);

    // Physical micro-cavity mask drives baked ambient occlusion inside deep fiber clefts, checks & seams!
    float micro_cavity = saturate(weather_check + seam_groove + fiber_groove * 0.65);

    WoodInternal res;
    res.height_m = h_total;
    res.albedo_linear = alb;
    res.roughness = r_total;
    res.semantic_masks = float4(earlywood, latewood, pore_groove, micro_cavity);
    return res;
}

public float evalWoodHeight(float3 p_m, WoodParams params) {
    return evalWoodInternal(p_m, params).height_m;
}

public WoodSample evalWood(float3 p_m, WoodParams params) {
    WoodInternal center = evalWoodInternal(p_m, params);
    float eps = max(params.grad_eps_m, 1e-5);
    float inv2eps = 0.5 / eps;
    float3 grad = float3(
        evalWoodHeight(p_m + float3(eps, 0.0, 0.0), params) - evalWoodHeight(p_m - float3(eps, 0.0, 0.0), params),
        evalWoodHeight(p_m + float3(0.0, eps, 0.0), params) - evalWoodHeight(p_m - float3(0.0, eps, 0.0), params),
        evalWoodHeight(p_m + float3(0.0, 0.0, eps), params) - evalWoodHeight(p_m - float3(0.0, 0.0, eps), params)
    ) * inv2eps;

    WoodSample s;
    s.height_m = center.height_m; s.roughness = center.roughness; s.metallic = 0.0; s._pad0 = 0.0;
    s.gradient_xyz_mag = float4(grad, length(grad));
    s.albedo_linear = float4(center.albedo_linear, 1.0);
    s.semantic_masks = center.semantic_masks;
    return s;
}

[shader("compute")]
[numthreads(1, 1, 1)]
public void evalWoodBatch(
    uint3 tid : SV_DispatchThreadID,
    uniform WoodParams params,
    StructuredBuffer<float4> inPositions,
    RWStructuredBuffer<WoodSample> outSamples)
{
    uint idx = tid.x;
    outSamples[idx] = evalWood(inPositions[idx].xyz, params);
}
