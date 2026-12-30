#pragma once
// =============================================================================
// Bob MatPipe R5 Photorealistic Footprints, Bekker-Wong & ContactStampBuffer
// License: MIT (clean-room implementation, zero external dependencies).
// Targets: Metal MSL (macOS), Vulkan SPIR-V, D3D12 HLSL SM 6.0 (Windows).
// =============================================================================

#include "material_kit.slang"

static const uint DS_REGIME_RIGID    = 0u;
static const uint DS_REGIME_ELASTIC  = 1u;
static const uint DS_REGIME_GRANULAR = 2u;
static const uint DS_REGIME_COHESIVE = 3u;

static const uint SOLE_NONE        = 0u;
static const uint SOLE_BOOT_LUGGED = 1u;
static const uint SOLE_HORSESHOE   = 2u;
static const uint SOLE_WAGON_WHEEL = 3u;
static const uint SOLE_AVIAN_CLAW  = 4u;

// Canonical 48-byte aligned dynamic stamp shared with Foliage (ground_interaction.slang).
struct ContactStamp {
    float3 world_pos;         // world-space XZ center (meters)
    uint   sole_type;         // SOLE_BOOT_LUGGED..SOLE_AVIAN_CLAW
    float  mass_kg;           // applied load (kg)
    float  contact_area_cm2;  // contact footprint area (cm^2)
    float  impact_factor;     // 1.0 standing, 1.35 walking, 2.2 running
    float  heading;           // yaw angle (radians)
    float  age_s;             // elapsed seconds since contact
    float  _pad0;
    float  _pad1;
    float  _pad2;
};

struct ContactLoad {
    float mass_kg;
    float contact_area_cm2;
    float impact_factor;
    uint  sole_profile;
};

struct DeformParams {
    uint  regime;              // 0=rigid, 1=elastic, 2=granular, 3=cohesive
    float yield_stress_kpa;    // dry yield limit (kPa)
    float stiffness_kpa;       // Bekker-Wong modulus (kPa)
    float plasticity;          // [0, 1]
    float recovery_rate;       // [0, 1] temporal rebound/erosion rate
    float max_indent_mm;       // physical indentation cap (mm)
    float rim_volume_ratio;    // [0, 1] displaced volume conservation
    float compact_darken;      // [0.35, 1.0] compacted trough albedo mult
    float angle_of_repose_deg; // [20, 90] sand~33, snow~40, cohesive mud~72
    float wetness;             // [0, 1]
    float porosity;            // [0, 1]
    uint  stamp_mode;          // 0=none, 1=boot, 2=horseshoe, 3=wagon, 4=avian, 10=boot_compare, 11=mud_showcase, 12=sand_repose
    float track_gauge;
    uint  seed;
};

DeformParams ds_default_params(uint seed) {
    DeformParams p;
    p.regime = DS_REGIME_RIGID; p.yield_stress_kpa = 80000.0f; p.stiffness_kpa = 250000.0f;
    p.plasticity = 0.0f; p.recovery_rate = 0.0f; p.max_indent_mm = 0.0f;
    p.rim_volume_ratio = 0.0f; p.compact_darken = 1.0f; p.angle_of_repose_deg = 90.0f;
    p.wetness = 0.0f; p.porosity = 0.5f; p.stamp_mode = 0u; p.track_gauge = 0.44f; p.seed = seed;
    return p;
}

float ds_compute_pressure_kpa(ContactLoad load) {
    float area_m2 = max(load.contact_area_cm2, 1.0f) * 1e-4f;
    return (max(load.mass_kg, 0.0f) * 9.81f * max(load.impact_factor, 0.0f)) / area_m2 / 1000.0f;
}

float ds_temporal_decay(float age_s, float recovery_rate) {
    return exp(-max(age_s, 0.0f) * max(recovery_rate, 0.0f) * 0.25f);
}

// Slump factor [0..1] from physical angle of repose: 72deg mud -> ~0.0, 40deg snow -> ~0.58, 33deg sand -> ~0.95.
float ds_repose_slump(float angle_of_repose_deg) {
    float rad = radians(clamp(angle_of_repose_deg, 20.0f, 89.0f));
    float inv_tan = 1.0f / max(tan(rad), 0.35f);
    return saturate((inv_tan - 0.32f) / 1.22f);
}

float ds_compute_sinkage_mm(DeformParams p, ContactLoad load, out float out_rim_mm) {
    out_rim_mm = 0.0f;
    if (p.regime == DS_REGIME_RIGID || p.plasticity <= 1e-6f || p.max_indent_mm <= 1e-6f) return 0.0f;
    float p_kpa = ds_compute_pressure_kpa(load);
    float wp = saturate(p.wetness) * saturate(p.porosity);
    bool porous_soil = (p.regime == DS_REGIME_GRANULAR || p.regime == DS_REGIME_COHESIVE);
    float eff_yield = p.yield_stress_kpa * (porous_soil ? max(1.0f - 0.68f * wp, 0.25f) : 1.0f);
    float eff_stiff = max(p.stiffness_kpa * (porous_soil ? max(1.0f - 0.60f * wp, 0.28f) : 1.0f), 1.0f);
    if (p_kpa <= eff_yield) return 0.0f;
    float n_exp = (p.regime == DS_REGIME_GRANULAR) ? 0.92f : ((p.regime == DS_REGIME_ELASTIC) ? 0.72f : 0.85f);
    float raw_mm = 19.0f * pow((p_kpa - eff_yield) / eff_stiff, n_exp) * saturate(p.plasticity);
    float sink = min(p.max_indent_mm, raw_mm);
    out_rim_mm = sink * clamp(p.rim_volume_ratio, 0.0f, 0.65f);
    return sink;
}

static float ds_wrap_delta(float a, float b) {
    float d = frac(a) - frac(b);
    return (d > 0.5f) ? (d - 1.0f) : ((d < -0.5f) ? (d + 1.0f) : d);
}

static float ds_sd_seg(float2 p, float2 a, float2 b) {
    float2 pa = p - a, ba = b - a;
    return length(pa - ba * saturate(dot(pa, ba) / max(dot(ba, ba), 1e-6f)));
}

static float ds_sd_rbox(float2 p, float2 b, float r) {
    float2 q = abs(p) - b + float2(r);
    return length(max(q, float2(0.0f))) + min(max(q.x, q.y), 0.0f) - r;
}

// 3-octave fractured soil/snow clods + radial tension fissures (ZERO smooth play-doh donut).
static float ds_rim_clods(float2 uv01, float2 q, uint seed) {
    float c1 = mk_fbm_tile(uv01, int2(22, 22), 2, 0.55f, seed + 503u);
    float c2 = mk_fbm_tile(uv01, int2(56, 56), 2, 0.58f, seed + 607u);
    float c3 = mk_vnoise_tile(uv01, int2(128, 128), seed + 709u);
    float ang = atan2(q.y, q.x);
    float2 rad_uv = float2(frac(ang * (3.0f / MK_TAU) + c1 * 0.22f), frac(length(q) * 7.5f + c2 * 0.15f));
    float fissure = smoothstep(0.24f, 0.48f, mk_vnoise_tile(rad_uv, int2(24, 16), seed + 751u));
    float raw = saturate(c1 * 0.44f + c2 * 0.36f + c3 * 0.20f);
    return pow(raw, 1.95f) * (0.20f + 0.80f * fissure);
}

// High-frequency torn substrate micro-grain (2048px resolution: never smooth/waxy on walls or floors).
static float ds_micro_grain(float2 uv01, uint seed) {
    float g1 = mk_vnoise_tile(uv01, int2(140, 140), seed + 911u);
    float g2 = mk_vnoise_tile(uv01, int2(320, 320), seed + 947u);
    float g3 = mk_vnoise_tile(uv01, int2(680, 680), seed + 983u);
    return g1 * 0.44f + g2 * 0.34f + g3 * 0.22f;
}

// 1. SOLE_BOOT_LUGGED: real anatomical outsole (perimeter edge teeth + staggered center lugs
//    + suction tear + toe drag + asymmetric heel-strike/toe-off fractured clods, ZERO donut).
static float3 ds_eval_boot_lugged(float2 q, float slump, float2 uv01, uint seed) {
    float w1 = mk_fbm_tile(uv01, int2(26, 26), 2, 0.56f, seed + 733u) - 0.5f;
    float w2 = mk_vnoise_tile(uv01, int2(76, 76), seed + 761u) - 0.5f;
    float edge_jit = w1 * lerp(0.0055f, 0.0115f, slump) + w2 * lerp(0.0028f, 0.0050f, slump);
    float widen = slump * 0.011f;

    float toe_zone = smoothstep(0.048f, 0.095f, q.y);
    float2 qd = q - float2(w1 * 0.0035f, toe_zone * 0.0045f);

    float2 qf = qd - float2(0.0025f * sin(qd.y * 22.0f), 0.036f);
    float d_fore = (length(qf / float2(0.037f + widen * 0.40f, 0.055f + widen * 0.40f)) - 1.0f) * 0.037f + edge_jit;
    float d_heel = ds_sd_rbox(qd - float2(-0.002f, -0.057f), float2(0.029f + widen * 0.28f, 0.029f + widen * 0.28f), 0.012f + slump * 0.004f) + edge_jit;
    float d_arch = ds_sd_rbox(qd - float2(0.009f, -0.014f), float2(0.017f + widen * 0.22f, 0.020f), 0.007f + slump * 0.004f) + edge_jit;
    float d_sole = min(min(d_fore, d_heel), d_arch);

    float bevel = lerp(0.0042f, 0.0135f, slump);
    float fore_m = smoothstep(bevel, -bevel * 1.05f, d_fore);
    float heel_m = smoothstep(bevel, -bevel * 1.05f, d_heel);
    float arch_m = smoothstep(bevel, -bevel, d_arch);

    float lateral_bias = saturate(0.88f + 0.16f * smoothstep(-0.025f, 0.025f, -q.x));
    float ball_press = 0.92f + 0.08f * exp(-pow((q.y - 0.032f) / 0.032f, 2.0f));
    float heel_press = 0.94f + 0.08f * smoothstep(-0.038f, -0.074f, q.y);
    float base_depth = max(max(fore_m * ball_press * lateral_bias, heel_m * heel_press * lateral_bias),
                           arch_m * lerp(0.20f, 0.44f, slump));

    float tear_warp = (mk_fbm_tile(uv01, int2(37, 31), 2, 0.56f, seed + 827u) - 0.5f) * 0.0052f;
    float2 qt = qd + float2(tear_warp, tear_warp * 0.85f);
    float d_pad = min(d_fore, d_heel);

    float perim_band  = smoothstep(0.003f, -0.003f, d_pad) * smoothstep(-0.017f, -0.009f, d_pad);
    float perim_teeth = smoothstep(-0.36f, 0.40f, sin(qt.y * 172.0f + sign(qt.x) * 0.48f));
    float perim_gap   = smoothstep(0.006f, 0.014f, abs(qt.x));

    float inner_mask  = smoothstep(-0.008f, -0.016f, d_pad);
    float fore_blocks = smoothstep(-0.34f, 0.42f, sin(qt.y * 158.0f + abs(qt.x) * 62.0f))
                      * smoothstep(-0.40f, 0.36f, cos(qt.x * 132.0f));
    float heel_blocks = smoothstep(-0.34f, 0.42f, sin(qt.y * 168.0f - abs(qt.x) * 50.0f))
                      * smoothstep(-0.40f, 0.36f, cos(qt.x * 124.0f));
    float center_lug  = lerp(heel_blocks, fore_blocks, smoothstep(-0.025f, 0.005f, q.y));

    float lug_soft = lerp(0.18f, 0.58f, slump);
    float lug_raw  = saturate(perim_band * perim_teeth * perim_gap + inner_mask * center_lug);
    float lug_pat  = smoothstep(0.14f - lug_soft * 0.10f, 0.72f + lug_soft * 0.18f, lug_raw);

    float tear_n = mk_fbm_tile(uv01, int2(47, 43), 2, 0.58f, seed + 863u) * 0.60f
                 + mk_vnoise_tile(uv01, int2(113, 107), seed + 887u) * 0.40f;
    float suction_tear = smoothstep(0.26f, 0.80f, tear_n);
    float lug_amp = lerp(0.46f, 0.22f, slump * slump);
    float tread_mod = lerp(1.0f - lug_amp, 1.0f, saturate(lug_pat * lerp(0.70f, 1.14f, suction_tear)));

    float toe_scuff = toe_zone * (mk_fbm_tile(uv01, int2(29, 13), 2, 0.55f, seed + 907u) - 0.5f) * 0.07f;
    float trough = saturate(base_depth * lerp(1.0f, tread_mod, max(fore_m, heel_m)) - toe_scuff * fore_m);

    float heel_push = smoothstep(-0.028f, -0.078f, q.y);
    float toe_push  = smoothstep(0.042f, 0.092f, q.y);
    float side_tiny = 0.06f * smoothstep(0.016f, 0.042f, abs(q.x)) * (1.0f - smoothstep(0.0f, 0.028f, abs(q.y + 0.014f)));
    float dir_mask  = saturate(max(heel_push * 0.95f, toe_push * 0.85f) + side_tiny);
    float rim_c = lerp(0.0075f, 0.016f, slump);
    float rim_w = lerp(0.0065f, 0.013f, slump);
    float rx = (d_sole - rim_c) / rim_w;
    float clods = ds_rim_clods(uv01, q, seed);
    float rim = exp(-rx * rx) * smoothstep(-0.001f, 0.0055f + slump * 0.004f, d_sole) * dir_mask * clods * 1.45f;

    float wall_band = saturate(4.0f * base_depth * (1.0f - base_depth));
    return float3(saturate(trough), saturate(rim), wall_band);
}

// 2. SOLE_HORSESHOE: thin broken organic rim (ZERO fat donut), hoof slip marks, torn mud frog/sole.
static float3 ds_eval_horseshoe(float2 q, float slump, float2 uv01, uint seed) {
    float w1 = mk_fbm_tile(uv01, int2(34, 34), 2, 0.56f, seed + 811u) - 0.5f;
    float w2 = mk_vnoise_tile(uv01, int2(88, 88), seed + 823u) - 0.5f;
    float edge_jit = w1 * lerp(0.004f, 0.009f, slump) + w2 * 0.0025f;
    float2 qh = q / float2(0.92f, 1.06f);
    float r = length(qh);
    float bevel = lerp(0.0042f, 0.013f, slump);

    float d_hoof = max(r - (0.050f + slump * 0.004f), -(q.y + 0.043f)) + edge_jit;
    float hoof_in = smoothstep(bevel, -bevel * 1.1f, d_hoof);

    float d_u = max(abs(r - 0.043f) - (0.0075f + slump * 0.0035f), -(q.y + 0.037f)) + edge_jit;
    float u_rim = smoothstep(bevel * 0.80f, -bevel * 0.85f, d_u);

    float frog_y = saturate((0.016f - q.y) / 0.050f);
    float frog_w = lerp(0.003f, 0.021f, frog_y);
    float frog_m = smoothstep(frog_w + 0.005f, frog_w - 0.004f, abs(q.x)) * smoothstep(0.020f, 0.006f, q.y) * smoothstep(-0.045f, -0.029f, q.y);
    float tear_in = mk_fbm_tile(uv01, int2(42, 42), 2, 0.58f, seed + 839u);
    float slip_groove = (mk_fbm_tile(uv01, int2(28, 12), 2, 0.55f, seed + 853u) - 0.5f) * 0.10f;
    float sole_depth = hoof_in * saturate(lerp(0.68f, 0.46f, frog_m) + (tear_in - 0.5f) * 0.22f + slip_groove);

    float ang = atan2(q.y, q.x);
    float nail = pow(saturate(cos(ang * 6.0f)), 10.0f) * smoothstep(0.003f, -0.003f, abs(r - 0.043f) - 0.003f) * step(-0.026f, q.y);
    float trough = max(sole_depth, u_rim * (0.92f + 0.08f * nail * (1.0f - slump)));

    float dir_h = saturate(smoothstep(-0.005f, 0.048f, q.y) * 0.90f + smoothstep(-0.010f, -0.044f, q.y) * 0.65f + 0.08f);
    float rx = (d_hoof - lerp(0.0065f, 0.013f, slump)) / lerp(0.0055f, 0.0105f, slump);
    float clods = ds_rim_clods(uv01, q, seed + 41u);
    float rim = exp(-rx * rx) * smoothstep(-0.001f, 0.0045f, d_hoof) * dir_h * clods * 1.35f;
    return float3(saturate(trough), saturate(rim), saturate(4.0f * hoof_in * (1.0f - hoof_in)));
}

// 3. SOLE_AVIAN_CLAW: 3 diverging front toes + 1 rear hallux toe + plantar pad.
static float3 ds_eval_avian_claw(float2 q, float slump) {
    float d1 = ds_sd_seg(q, float2(0.0f, 0.0f), float2( 0.000f,  0.044f)) - 0.0042f;
    float d2 = ds_sd_seg(q, float2(0.0f, 0.0f), float2(-0.024f,  0.034f)) - 0.0038f;
    float d3 = ds_sd_seg(q, float2(0.0f, 0.0f), float2( 0.024f,  0.034f)) - 0.0038f;
    float d4 = ds_sd_seg(q, float2(0.0f, 0.0f), float2( 0.000f, -0.022f)) - 0.0036f;
    float d = min(min(min(d1, d2), min(d3, d4)), length(q) - 0.0085f);
    float bevel = lerp(0.0035f, 0.010f, slump);
    float trough = smoothstep(bevel, -bevel, d);
    float rx = (d - 0.0065f) / 0.0055f;
    float rim = exp(-rx * rx) * smoothstep(-0.001f, 0.0035f, d) * 0.45f;
    return float3(saturate(trough), saturate(rim), saturate(4.0f * trough * (1.0f - trough)));
}

// Preserves 2048px fine grain everywhere (ZERO play-doh smoothing!).
// Only suppresses stretched large pebbles narrowly on steep cohesive-mud walls/floors,
// immediately replacing them with high-frequency torn mud/clay micro-grain.
void ds_slope_shear_breakup(inout MaterialEvalOut m, float2 uv01, float wall_slope, float trough_mask, float rim_mask, float sink_mm, DeformParams p) {
    float active = saturate(max(max(wall_slope, trough_mask), rim_mask));
    if (active <= 1e-4f || sink_mm <= 1e-4f) return;

    float micro = ds_micro_grain(uv01, p.seed);
    float luma  = dot(m.albedo, float3(0.2126f, 0.7152f, 0.0722f));
    bool is_snow = (luma > 0.62f);
    bool is_sand = (p.regime == DS_REGIME_GRANULAR) || (!is_snow && luma > 0.34f);

    if (is_snow) {
        // NEVER smooth snow! Inject crisp crystalline snow micro-sparkle on walls, floor, and crumbled edges
        float crumb = mk_fbm_tile(uv01, int2(54, 54), 2, 0.58f, p.seed + 929u);
        float crystal = (micro - 0.5f) * 1.85f * active + (crumb - 0.5f) * 1.25f * saturate(wall_slope + rim_mask);
        m.height_mm += crystal;
        // Subtle icy-blue subsurface shadow tint inside deep compacted snow trough (matches real snow photos)
        float3 cool_tint = float3(0.89f, 0.935f, 0.995f);
        m.albedo = clamp(m.albedo * lerp(float3(1.0f), cool_tint, trough_mask * 0.62f) * lerp(0.95f, 1.04f, micro), float3(0.02f), float3(0.98f));
        m.roughness = clamp(max(m.roughness, 0.44f) + (0.5f - micro) * 0.12f * active, 0.36f, 0.98f);
        return;
    }

    if (is_sand) {
        // NEVER turn sand (dry or wet beach) into smooth waxy clay! Preserve 100% of fine quartz sand grains
        float grain = (micro - 0.5f) * 1.65f * active;
        m.height_mm += grain;
        m.albedo = clamp(m.albedo * lerp(0.92f, 1.06f, micro), float3(0.02f), float3(0.96f));
        m.roughness = clamp(max(m.roughness * (1.0f - p.wetness * 0.18f * trough_mask), 0.38f) + (0.5f - micro) * 0.10f, 0.34f, 0.98f);
        return;
    }

    float pebble_suppress = saturate(smoothstep(0.25f, 0.68f, wall_slope) * 0.94f + smoothstep(0.22f, 0.75f, trough_mask) * 0.86f);
    if (pebble_suppress > 1e-4f) {
        float torn_macro = mk_fbm_tile(uv01, int2(37, 31), 3, 0.58f, p.seed + 919u);
        float3 mud_col = lerp(m.albedo, float3(0.160f, 0.120f, 0.082f), 0.62f) * lerp(0.74f, 1.18f, torn_macro * 0.52f + micro * 0.48f);
        m.albedo    = clamp(lerp(m.albedo, mud_col, pebble_suppress * 0.88f), float3(0.015f), float3(0.95f));
        m.roughness = clamp(lerp(m.roughness, lerp(0.40f, 0.82f, 1.0f - p.wetness * 0.55f), pebble_suppress * 0.72f) + (0.5f - micro) * 0.12f, 0.08f, 1.0f);
        // Press large pebbles into the mud while keeping high-frequency torn clay micro-relief!
        m.height_mm = lerp(m.height_mm, m.height_mm * 0.18f, pebble_suppress)
                    + (torn_macro - 0.5f) * 2.2f * pebble_suppress
                    + (micro - 0.5f) * 1.7f * active;
    } else {
        // Outer rim clods keep full natural soil/gravel micro-grain
        m.height_mm += (micro - 0.5f) * 1.3f * rim_mask;
    }
}

static void ds_apply_depth(inout MaterialEvalOut m, float2 uv01, float trough, float rim, float wall_band, float sink_mm, float rim_mm, DeformParams p) {
    if (sink_mm <= 1e-6f || (trough <= 1e-6f && rim <= 1e-6f)) return;
    float tr = saturate(trough), rm = saturate(rim);
    float depth_norm = saturate(sink_mm / max(p.max_indent_mm, 1.0f));
    float slump = ds_repose_slump(p.angle_of_repose_deg);
    float wall_slope = saturate(wall_band * max(depth_norm, 0.45f) * lerp(1.20f, 0.55f, slump));

    ds_slope_shear_breakup(m, uv01, wall_slope, tr, rm, sink_mm, p);

    float micro = ds_micro_grain(uv01, p.seed + 37u);
    float rim_scale = lerp(0.55f, 0.32f, slump);
    float clod_h = rm * rim_mm * rim_scale + (micro - 0.48f) * 1.85f * rm * saturate(rim_mm / 6.0f);
    m.height_mm += clod_h - tr * sink_mm;

    float darken = lerp(1.0f, clamp(p.compact_darken, 0.35f, 1.0f), tr * (0.35f + 0.65f * depth_norm));
    m.albedo = clamp(m.albedo * darken, float3(0.015f), float3(0.98f));
    float luma = dot(m.albedo, float3(0.2126f, 0.7152f, 0.0722f));
    float min_r = (luma > 0.30f || p.regime == DS_REGIME_GRANULAR) ? 0.36f : 0.14f;
    float r_comp = max(m.roughness * ((luma > 0.30f) ? 0.85f : 0.68f), min_r);
    m.roughness = clamp(lerp(m.roughness, r_comp, tr * depth_norm * 0.80f) + rm * 0.06f * depth_norm, 0.06f, 1.0f);
    m.cavity = saturate(m.cavity + tr * 0.52f * depth_norm);
    m.ao     = saturate(m.ao * (1.0f - tr * 0.26f * depth_norm));
}

void ds_apply_wagon_rut(inout MaterialEvalOut m, float2 uv01, DeformParams p, ContactLoad load) {
    float rim_mm = 0.0f;
    float sink_mm = ds_compute_sinkage_mm(p, load, rim_mm);
    if (sink_mm <= 1e-6f) return;
    float2 uv = frac(uv01);
    float slump = ds_repose_slump(p.angle_of_repose_deg);
    float jitter = (mk_fbm_tile(uv, int2(10, 24), 2, 0.55f, p.seed + 311u) - 0.5f) * 0.010f;
    float meander = sin(uv.y * MK_TAU + float(p.seed & 31u) * 0.21f) * 0.014f + jitter;
    float d = min(abs(ds_wrap_delta(uv.x, frac(0.14f + meander))),
                  abs(ds_wrap_delta(uv.x, frac(0.14f + clamp(p.track_gauge, 0.22f, 0.65f) + meander))));
    float half_w = 0.044f + slump * 0.010f;
    float strake = 0.88f + 0.12f * sin(uv.y * MK_TAU * 14.0f + mk_fbm_tile(uv, int2(6, 14), 2, 0.55f, p.seed + 313u) * 3.5f);
    float trough = (1.0f - smoothstep(half_w * 0.42f, half_w * (1.08f + slump * 0.28f), d)) * strake;

    float rx = (d - half_w * 1.16f) / (half_w * 0.26f);
    float clods = ds_rim_clods(uv01, float2(d * 2.0f, uv.y - 0.5f), p.seed + 19u);
    float rim = exp(-rx * rx) * smoothstep(half_w * 0.78f, half_w * 1.02f, d) * clods * 1.15f;
    ds_apply_depth(m, uv01, trough, rim, saturate(4.0f * trough * (1.0f - trough)), min(sink_mm, 24.0f), min(rim_mm, 5.5f), p);
}

// Environment-driven sand ripple modulation (wind_exposure=0.0 -> pure loose/flat sand; 1.0 -> full desert ripples).
void ds_apply_wind_exposure_sand(inout MaterialEvalOut m, float2 uv01, float wind_exposure, uint seed) {
    float w = saturate(wind_exposure);
    if (w >= 0.999f) return;
    float swell = (mk_fbm_tile(uv01, int2(3, 2), 3, 0.52f, seed + 71u) - 0.5f) * 2.6f;
    float grain = (mk_vnoise_tile(uv01, int2(521, 509), seed + 349u) * 0.55f + mk_vnoise_tile(uv01, int2(967, 953), seed + 419u) * 0.45f - 0.5f) * 2.3f;
    m.height_mm = lerp(swell + grain, m.height_mm, w);
    m.ao        = lerp(saturate(0.95f + grain * 0.04f), m.ao, w);
    m.cavity    = lerp(0.08f, m.cavity, w);
}

void ds_apply_footprint_aged(inout MaterialEvalOut m, float2 uv01, DeformParams p, ContactLoad load, float2 center_uv, float angle_rad, float mirror_x, float age_s) {
    float rim_mm = 0.0f;
    float sink_mm = ds_compute_sinkage_mm(p, load, rim_mm);
    float decay = ds_temporal_decay(age_s, p.recovery_rate);
    sink_mm *= decay; rim_mm *= decay;
    if (sink_mm <= 1e-6f) return;
    float slump = ds_repose_slump(p.angle_of_repose_deg);
    float2 loc = mk_rot2(float2(ds_wrap_delta(uv01.x, center_uv.x), ds_wrap_delta(uv01.y, center_uv.y)), angle_rad);
    loc.x *= mirror_x;
    float3 res = (load.sole_profile == SOLE_HORSESHOE) ? ds_eval_horseshoe(loc, slump, uv01, p.seed)
               : ((load.sole_profile == SOLE_AVIAN_CLAW) ? ds_eval_avian_claw(loc, slump) : ds_eval_boot_lugged(loc, slump, uv01, p.seed));
    ds_apply_depth(m, uv01, res.x, res.y, res.z, sink_mm, rim_mm, p);
}

void ds_apply_footprint(inout MaterialEvalOut m, float2 uv01, DeformParams p, ContactLoad load, float2 center_uv, float angle_rad, float mirror_x) {
    ds_apply_footprint_aged(m, uv01, p, load, center_uv, angle_rad, mirror_x, 0.0f);
}

// Dynamic ContactStampBuffer evaluator shared with Foliage (ground_interaction.slang).
void ds_eval_contact_buffer(inout MaterialEvalOut m, float3 world_pos, DeformParams p, StructuredBuffer<ContactStamp> stamps, uint stamp_count, float tile_m) {
    if (p.regime == DS_REGIME_RIGID || p.plasticity <= 1e-6f || stamp_count == 0u) return;
    float inv_tile = 1.0f / max(tile_m, 0.1f);
    float2 uv01 = frac(world_pos.xz * inv_tile);
    uint n = min(stamp_count, 32u);
    for (uint i = 0u; i < n; ++i) {
        ContactStamp st = stamps[i];
        float2 d_m = world_pos.xz - st.world_pos.xz;
        if (dot(d_m, d_m) > 0.25f) continue;
        ContactLoad load = { st.mass_kg, st.contact_area_cm2, st.impact_factor, st.sole_type };
        ds_apply_footprint_aged(m, uv01, p, load, frac(st.world_pos.xz * inv_tile), st.heading, 1.0f, st.age_s);
    }
}

void ds_apply_deform(inout MaterialEvalOut m, float2 uv01, DeformParams p) {
    if (p.regime == DS_REGIME_RIGID || p.plasticity <= 1e-6f || p.stamp_mode == 0u) return;
    if (p.stamp_mode == 10u) {
        ContactLoad light_boot = { 30.0f, 220.0f, 1.35f, SOLE_BOOT_LUGGED };
        ContactLoad heavy_boot = { 110.0f, 220.0f, 1.35f, SOLE_BOOT_LUGGED };
        ds_apply_footprint(m, uv01, p, light_boot, float2(0.19f, 0.28f),  0.08f, -1.0f);
        ds_apply_footprint(m, uv01, p, heavy_boot, float2(0.37f, 0.28f), -0.08f,  1.0f);
    } else if (p.stamp_mode == 11u) {
        ContactLoad wheel = { 400.0f, 65.0f, 1.15f, SOLE_WAGON_WHEEL };
        ContactLoad boot  = { 110.0f, 220.0f, 1.35f, SOLE_BOOT_LUGGED };
        ContactLoad hoof  = { 250.0f, 95.0f, 1.40f, SOLE_HORSESHOE };
        ds_apply_wagon_rut(m, uv01, p, wheel);
        ds_apply_footprint(m, uv01, p, boot, float2(0.28f, 0.27f), -0.10f, 1.0f);
        ds_apply_footprint(m, uv01, p, hoof, float2(0.41f, 0.34f),  0.18f, 1.0f);
        ds_apply_footprint(m, uv01, p, hoof, float2(0.40f, 0.16f), -0.14f, 1.0f);
    } else if (p.stamp_mode == 12u) {
        ContactLoad heavy_boot = { 110.0f, 220.0f, 1.35f, SOLE_BOOT_LUGGED };
        ds_apply_footprint(m, uv01, p, heavy_boot, float2(0.19f, 0.28f),  0.06f, -1.0f);
        ds_apply_footprint(m, uv01, p, heavy_boot, float2(0.37f, 0.28f), -0.06f,  1.0f);
    } else if (p.stamp_mode == 3u) {
        ContactLoad wheel = { 400.0f, 65.0f, 1.15f, SOLE_WAGON_WHEEL };
        ds_apply_wagon_rut(m, uv01, p, wheel);
    } else {
        uint prof = (p.stamp_mode == 2u) ? SOLE_HORSESHOE : ((p.stamp_mode == 4u) ? SOLE_AVIAN_CLAW : SOLE_BOOT_LUGGED);
        ContactLoad load = (prof == SOLE_HORSESHOE) ? ContactLoad(250.0f, 95.0f, 1.40f, prof)
                         : ((prof == SOLE_AVIAN_CLAW) ? ContactLoad(3.5f, 14.0f, 1.25f, prof) : ContactLoad(85.0f, 220.0f, 1.35f, prof));
        for (int i = 0; i < 4; ++i) {
            float side = (i % 2 == 0) ? -1.0f : 1.0f;
            ds_apply_footprint(m, uv01, p, load, float2(0.28f + side * 0.09f, frac((float(i) + 0.5f) * 0.25f)), side * -0.14f, side);
        }
    }
}

void ds_height_blend_overlay(inout MaterialEvalOut base_m, MaterialEvalOut over_m, float mask_raw, float h_min_mm, float h_span_mm, float rim_mm) {
    float m = saturate(mask_raw);
    float hA = saturate((base_m.height_mm - h_min_mm) / max(h_span_mm, 1e-3f));
    float hB = saturate((over_m.height_mm - h_min_mm) / max(h_span_mm, 1e-3f));
    float c = 0.055f;
    float wB = (m <= 1e-6f) ? 0.0f : ((m >= 1.0f - 1e-6f) ? 1.0f : smoothstep(-c, c, lerp(-0.5f - c, 0.5f + c, m) + 0.5f * (hB - hA)));
    float contact_ao = 1.0f - smoothstep(0.01f, 0.18f, wB) * (1.0f - smoothstep(0.28f, 0.62f, wB)) * 0.48f;
    base_m.albedo = lerp(base_m.albedo, over_m.albedo, wB); base_m.roughness = lerp(base_m.roughness, over_m.roughness, wB);
    base_m.height_mm = lerp(base_m.height_mm, over_m.height_mm, wB) + smoothstep(0.15f, 0.85f, wB) * max(rim_mm, 0.0f);
    base_m.ao = saturate(lerp(base_m.ao, over_m.ao, wB) * contact_ao); base_m.cavity = lerp(base_m.cavity, over_m.cavity, wB);
}

#ifndef MAT_PIPE_NO_STANDALONE_ENTRY
[shader("compute")]
[numthreads(1, 1, 1)]
void evalDeformStampBatch(
    uint3 tid : SV_DispatchThreadID,
    uniform DeformParams params,
    uniform uint stamp_count,
    StructuredBuffer<float4> inWorldPos,
    StructuredBuffer<ContactStamp> inStamps,
    RWStructuredBuffer<MaterialEvalOut> ioSamples
) {
    uint idx = tid.x;
    MaterialEvalOut m = ioSamples[idx];
    ds_eval_contact_buffer(m, inWorldPos[idx].xyz, params, inStamps, stamp_count, 0.90f);
    ioSamples[idx] = m;
}
#endif
