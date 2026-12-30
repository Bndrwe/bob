// =============================================================================
// Bob Express Material: Imbricated Rooster Contour Feathers (AAA Bio-Surface)
// License: MIT (clean-room implementation, zero external dependencies).
// Targets: Metal MSL/AIR (macOS), Vulkan SPIR-V 1.5, D3D12 HLSL SM 6.0 (Windows).
// =============================================================================
#pragma once
#include "../material_kit.slang"

MaterialEcoTraits defaultFeatherLayeredEcoTraits(uint seed) {
    MaterialEcoTraits e = mk_default_eco_traits(seed);
    e.wetness = 0.0f; e.wear = 0.18f; e.moss_cover = 0.0f; e.dust = 0.06f; e.scale_m = 0.90f;
    return e;
}

MaterialEcoTraits defaultFeatherLayeredEcoTraits() {
    return defaultFeatherLayeredEcoTraits(42u);
}

// Kajiya-Kay anisotropic sheen lobe perpendicular to barb tangent T_barb.
float fl_kajiya_kay_sheen(float3 T_barb, float3 H, float roughness) {
    float3 t_in = mk_finite_safe3(T_barb, float3(0.0f, 1.0f, 0.0f));
    float3 h_in = mk_finite_safe3(H, float3(0.0f, 0.0f, 1.0f));
    float  t_l2 = dot(t_in, t_in);
    float  h_l2 = dot(h_in, h_in);
    float3 T = (t_l2 > 1e-8f) ? (t_in * rsqrt(t_l2)) : float3(0.0f, 1.0f, 0.0f);
    float3 h = (h_l2 > 1e-8f) ? (h_in * rsqrt(h_l2)) : float3(0.0f, 0.0f, 1.0f);
    float  r = clamp(mk_finite_safe(roughness, 0.50f), 0.08f, 0.98f);
    float  tdh = clamp(dot(T, h), -1.0f, 1.0f);
    float  sin_th = sqrt(saturate(1.0f - tdh * tdh));
    float  exp_p = lerp(52.0f, 4.0f, r * r);
    return saturate(exp2(log2(max(sin_th, 1e-4f)) * exp_p));
}

// Biological thin-film iridescence (rooster tail/wing/neck: emerald-black -> petrol-blue -> golden-copper).
float3 fl_iridescence_tint(float NdotV, float amt) {
    float nv = clamp(mk_finite_safe(NdotV, 0.5f), 0.0f, 1.0f);
    float a  = clamp(mk_finite_safe(amt, 0.0f), 0.0f, 1.0f);
    float3 emerald_blk = float3(0.018f, 0.120f, 0.068f);
    float3 petrol_blue = float3(0.022f, 0.100f, 0.155f);
    float3 gold_copper = float3(0.470f, 0.250f, 0.052f);
    float3 irid = (nv < 0.5f)
        ? lerp(gold_copper, petrol_blue, smoothstep(0.05f, 0.50f, nv))
        : lerp(petrol_blue, emerald_blk, smoothstep(0.50f, 0.95f, nv));
    return irid * a;
}

struct FlSample {
    float  mask;        // [0, 1] feather coverage
    float  sdf_edge;    // signed distance to contour (<0 inside, >0 outside)
    float  height_mm;   // cell-invariant shingle height in mm
    float  rachis;      // [0, 1] central quill mask
    float  barb_ridge;  // [0, 1] crisp high-frequency V-barb ridge
    float  barb_clump;  // [0, 1] natural clumped barb bundle tone
    float  split_cut;   // [0, 1] natural vane split notch
    float  v_norm;      // [0, 1] root -> free tip
    float  u_norm;      // [-1, 1] lateral coordinate relative to width
    float  tone_id;     // per-feather pigment variation
    float  dark_id;     // per-feather dark covert trait
    float2 barb_dir2;   // 2D tangent along barbs for Kajiya-Kay sheen
};

static FlSample fl_eval_single_feather(float2 rel, int2 cell_id, uint seed) {
    FlSample o;
    o.mask = 0.0f; o.sdf_edge = 1.0f; o.height_mm = -2.2f;
    o.rachis = 0.0f; o.barb_ridge = 0.5f; o.barb_clump = 0.5f; o.split_cut = 0.0f;
    o.v_norm = 0.0f; o.u_norm = 0.0f; o.tone_id = 0.5f; o.dark_id = 0.0f;
    o.barb_dir2 = float2(0.57f, 0.82f);

    float2 r0 = mk_hash22(cell_id, seed + 17u);
    float2 r1 = mk_hash22(cell_id, seed + 73u);
    float2 r2 = mk_hash22(cell_id, seed + 149u);

    // Organic tilt (+-12 deg), multi-scale size diversity, and natural sickle curve
    float tilt   = (r0.x * 2.0f - 1.0f) * 0.21f;
    float2 loc   = mk_rot2(rel, tilt);
    float len_sc = lerp(0.76f, 1.46f, r0.y);
    float wid_sc = lerp(0.68f, 1.30f, r1.x);
    float bend   = (r1.y * 2.0f - 1.0f) * 0.28f;

    // v in [0, 1]: 0 = root (upstream), 1 = free overlapping tip (downstream)
    float v = (loc.y + 0.48f) / (2.30f * len_sc);
    if (v < -0.18f || v > 1.22f) return o;
    float v_c = saturate(v);
    float u   = (loc.x - bend * v_c * v_c) / max(wid_sc, 0.45f);

    // Tapered lanceolate/ovate rooster contour silhouette with organic asymmetry
    float sgn_u  = (u >= 0.0f) ? 1.0f : -1.0f;
    float asym   = 1.0f + (r2.x - 0.5f) * 0.22f * sgn_u;
    float wobble = sin(v_c * 8.1f + r2.y * MK_TAU) * 0.030f + sin(v_c * 17.3f + r0.x * MK_TAU) * 0.016f;
    float w_base = exp2(log2(max(v_c, 1e-4f)) * 0.40f) * exp2(log2(max(1.0f - v_c, 1e-4f)) * 0.72f) * 2.28f;
    float half_w = max(0.015f, (0.55f * w_base + wobble) * asym);

    float au  = abs(u);
    float u_n = clamp(au / half_w, 0.0f, 1.6f);

    // Curved V-barb coordinate (~32-38 deg from rachis)
    float barb_slope = lerp(0.56f, 0.82f, r0.y) + 0.22f * u_n;
    float barb_s     = v_c - au * barb_slope;

    // Natural vane splits: 3-4 irregular V-notches along barb trajectory at outer margin
    float sp1 = lerp(0.24f, 0.46f, r0.x);
    float sp2 = lerp(0.48f, 0.70f, r1.y);
    float sp3 = lerp(0.68f, 0.86f, r2.x);
    float sp4 = lerp(0.36f, 0.80f, r2.y);
    float d1 = abs(barb_s - sp1) + ((sgn_u * ((r0.y > 0.5f) ? 1.0f : -1.0f) < 0.0f) ? 0.5f : 0.0f);
    float d2 = abs(barb_s - sp2) + ((sgn_u * ((r1.x > 0.5f) ? -1.0f : 1.0f) < 0.0f) ? 0.5f : 0.0f);
    float d3 = abs(barb_s - sp3) + ((sgn_u * ((r2.y > 0.5f) ? 1.0f : -1.0f) < 0.0f) ? 0.5f : 0.0f);
    float d4 = abs(barb_s - sp4) + ((sgn_u * ((r0.x > 0.5f) ? -1.0f : 1.0f) < 0.0f) ? 0.5f : 0.0f);
    float d_sp = min(min(d1, d2), min(d3, d4));
    float split_env = smoothstep(0.44f, 0.94f, u_n) * smoothstep(0.14f, 0.30f, v_c) * smoothstep(0.99f, 0.86f, v_c);
    float split_cut = (1.0f - smoothstep(0.006f, 0.025f, d_sp)) * split_env;

    // Wispy serrated barb-tip margin
    float b_edge_f  = barb_s * lerp(46.0f, 70.0f, r2.y) + r1.x * 11.0f;
    float edge_wisp = (sin(b_edge_f * MK_TAU) * 0.55f + sin(b_edge_f * 2.37f * MK_TAU + r0.y * 6.0f) * 0.45f) * 0.028f;
    float eff_w     = half_w * (1.0f - split_cut * 0.46f) + edge_wisp * smoothstep(0.16f, 0.78f, v_c);
    float sdf_lat   = au - eff_w;
    float sdf_tip   = max(-v, v - 1.0f) * 1.40f;
    float sdf       = max(sdf_lat, sdf_tip);

    float mask = 1.0f - smoothstep(-0.020f, 0.014f, sdf);
    o.sdf_edge = sdf;
    o.mask = mask;
    if (mask <= 1e-4f) return o;

    // Central rachis (quill shaft): slender, subtly raised, tapering smoothly to tip
    float rachis_w = lerp(0.042f, 0.008f, smoothstep(0.0f, 0.90f, v_c));
    float rachis_d = au / max(rachis_w, 0.007f);
    float rachis   = sqrt(saturate(1.0f - min(rachis_d * rachis_d, 1.0f))) * smoothstep(0.95f, 0.78f, v_c);

    // Crisp 2048px keratin V-barbs + cross-barbule micro-structure (broadband natural texture!)
    float barb_freq = lerp(52.0f, 84.0f, r2.y);
    float b_coord   = barb_s * barb_freq + r1.x * 19.0f;
    int   b_idx     = int(floor(b_coord));
    float b_jit     = mk_hash21(int2(b_idx, cell_id.x * 37 + cell_id.y * 13), seed + 251u);
    float b_ph      = frac(b_coord + (b_jit - 0.5f) * 0.42f);

    float clump_c = barb_s * lerp(11.0f, 21.0f, r0.y) + r2.x * 7.0f;
    int   c_idx   = int(floor(clump_c));
    float c_jit0  = mk_hash21(int2(c_idx,     cell_id.x * 19 + cell_id.y), seed + 307u);
    float c_jit1  = mk_hash21(int2(c_idx + 1, cell_id.x * 19 + cell_id.y), seed + 307u);
    float clump_v = lerp(c_jit0, c_jit1, smoothstep(0.0f, 1.0f, frac(clump_c)));

    float b_fine    = 0.5f + 0.5f * sin(b_ph * MK_TAU);
    float b_barbule = 0.5f + 0.5f * sin((b_coord * 2.17f + au * 34.0f + b_jit * 5.0f) * MK_TAU);
    float barb_ridge = saturate((b_fine * 0.56f + b_barbule * 0.24f + clump_v * 0.20f) * lerp(0.74f, 1.24f, b_jit));
    barb_ridge = lerp(barb_ridge, 0.74f, rachis * 0.85f);

    // Physical shingle elevation (2.6-4.2 mm tip overlap step, cell-boundary invariant!)
    float shingle_ramp = lerp(-1.70f, 2.00f, smoothstep(0.04f, 0.88f, v_c)) - smoothstep(0.88f, 1.0f, v_c) * 0.35f;
    float lat_arch     = sqrt(saturate(1.0f - min(u_n * u_n, 1.0f)));
    float dome_mm      = lat_arch * lerp(0.45f, 1.05f, sin(v_c * MK_PI)) + rachis * lerp(0.52f, 0.12f, v_c);
    float micro_mm     = (barb_ridge - 0.5f) * 0.42f + (clump_v - 0.5f) * 0.24f - split_cut * 0.65f;
    float cell_lift    = (r1.y - 0.5f) * 0.50f;

    float2 b_loc = normalize(float2(sgn_u * 0.574f, 0.819f));
    o.barb_dir2  = mk_rot2(b_loc, -tilt);
    o.height_mm  = shingle_ramp + dome_mm + micro_mm + cell_lift;
    o.rachis     = rachis;
    o.barb_ridge = barb_ridge;
    o.barb_clump = clump_v;
    o.split_cut  = split_cut;
    o.v_norm     = v_c;
    o.u_norm     = clamp(u / max(half_w, 0.05f), -1.0f, 1.0f);
    o.tone_id    = r1.x;
    o.dark_id    = r2.x;
    return o;
}

static MaterialEvalOut fl_eval_core(float2 uv01, float2 flow_dir, MaterialEcoTraits eco, float iridescence_amt) {
    uint seed = eco.seed;
    float irid_amt = clamp(mk_finite_safe(iridescence_amt, 0.55f), 0.0f, 1.0f);

    // Align UV to flow_dir (exact periodic wrapping for default (0, 1))
    float2 fd = mk_finite_safe3(float3(flow_dir, 0.0f), float3(0.0f, 1.0f, 0.0f)).xy;
    float fd_len = length(fd);
    float2 dir = (fd_len > 1e-5f) ? (fd / fd_len) : float2(0.0f, 1.0f);
    bool is_default_flow = (abs(dir.x) < 1e-4f && dir.y > 0.999f);
    float2 uv_flow = is_default_flow
        ? frac(uv01)
        : float2(uv01.x * dir.y - uv01.y * dir.x, uv01.x * dir.x + uv01.y * dir.y);

    // Multi-scale organic plumage flow warp (gentle low-freq flow + meso variation)
    float2 uv_w = mk_domain_warp_tile(uv_flow, int2(2, 2), 0.062f, seed + 11u);
    uv_w = mk_domain_warp_tile(uv_w, int2(4, 4), 0.024f, seed + 37u);

    // Higher density coprime lattice (14 x 17) spreads macro energy broadly across FFT spectrum!
    const int2 kGrid = int2(14, 17);
    float2 q = uv_w * float2(kGrid);
    int2 base = int2(floor(q));
    float2 f = q - float2(base);

    float best_prio = -1e9f;
    float overhang_shadow = 0.0f;
    FlSample best_s;
    best_s.mask = 0.0f; best_s.sdf_edge = 1.0f; best_s.height_mm = -4.0f;
    best_s.rachis = 0.0f; best_s.barb_ridge = 0.5f; best_s.barb_clump = 0.5f; best_s.split_cut = 0.0f;
    best_s.v_norm = 0.5f; best_s.u_norm = 0.0f; best_s.tone_id = 0.5f; best_s.dark_id = 0.0f;
    best_s.barb_dir2 = float2(0.57f, 0.82f);

    // Back-to-front painter's traversal: dy = +1 (downstream) -> dy = -2 (upstream/top)
    for (int dy = 1; dy >= -2; --dy) {
        int cy = mk_wrap_i(base.y + dy, kGrid.y);
        float row_stagger = mk_hash21(int2(cy, 19), seed + 503u);
        for (int dx = -1; dx <= 1; ++dx) {
            int cx = mk_wrap_i(base.x + dx, kGrid.x);
            int2 cid = int2(cx, cy);

            float2 jit = (mk_hash22(cid, seed + 3u) - 0.5f) * float2(0.68f, 0.52f);
            float2 center = float2(float(dx) + row_stagger - 0.5f, float(dy)) + float2(0.5f, 0.5f) + jit;
            float2 rel = f - center;

            FlSample cand = fl_eval_single_feather(rel, cid, seed);
            float tie = mk_hash21(cid, seed + 313u) * 0.55f + (((cx & 1) != 0) ? 0.22f : 0.0f);
            float cand_prio = float(-dy) * 4.0f + tie;

            if (cand.mask > 0.35f && cand_prio > best_prio) {
                best_prio = cand_prio;
                best_s = cand;
                overhang_shadow = 0.0f;
            } else if (cand_prio > best_prio && cand.sdf_edge > -0.02f && cand.sdf_edge < 0.36f) {
                float prox = 1.0f - smoothstep(-0.01f, 0.34f, cand.sdf_edge);
                float dir_w = saturate(0.48f + 0.52f * saturate(rel.y * 0.75f));
                overhang_shadow = max(overhang_shadow, prox * dir_w);
            }
        }
    }

    // Macro plumage undulation + high-frequency 2048px keratin barbule grain
    float macro_n = mk_fbm_tile(uv_flow, int2(3, 3), 3, 0.52f, seed + 401u);
    float patch_n = mk_fbm_tile(uv_flow, int2(5, 5), 3, 0.55f, seed + 431u);
    float micro_n = mk_fbm_tile(uv_w, int2(96, 96), 3, 0.58f, seed + 463u);

    float h_mm = (best_s.mask > 0.01f)
        ? (best_s.height_mm + (macro_n - 0.5f) * 1.90f + (micro_n - 0.5f) * 0.42f)
        : (-4.20f + (macro_n - 0.5f) * 1.40f);
    h_mm = clamp(h_mm, -9.0f, 7.0f);

    // Rich Rooster Contour/Hackle Palette (linear RGB, matched to real macro photo):
    // Deep mahogany-espresso root -> saturated russet-copper body -> luminous golden-amber tips
    float tone_mix = saturate(best_s.tone_id * 0.65f + patch_n * 0.35f);
    float3 base_dark   = float3(0.024f, 0.009f, 0.004f);
    float3 mid_copper  = lerp(float3(0.200f, 0.045f, 0.008f), float3(0.430f, 0.128f, 0.018f), tone_mix);
    float3 tip_golden  = lerp(float3(0.460f, 0.170f, 0.024f), float3(0.740f, 0.340f, 0.055f), tone_mix);
    float3 quill_col   = lerp(float3(0.058f, 0.022f, 0.008f), float3(0.580f, 0.290f, 0.068f), smoothstep(0.12f, 0.88f, best_s.v_norm));

    float v_g = best_s.v_norm;
    float edge_gold = smoothstep(0.45f, 0.95f, abs(best_s.u_norm)) * smoothstep(0.30f, 0.85f, v_g);
    float3 f_col = lerp(base_dark, mid_copper, smoothstep(0.08f, 0.54f, v_g));
    f_col = lerp(f_col, tip_golden, saturate(smoothstep(0.52f, 0.96f, v_g) + edge_gold * 0.32f));

    // Glossy obsidian-emerald dark covert accents (~14% of feathers)
    float dark_mix = smoothstep(0.83f, 0.95f, best_s.dark_id);
    f_col = lerp(f_col, float3(0.018f, 0.020f, 0.014f), dark_mix * (1.0f - smoothstep(0.76f, 0.98f, v_g) * 0.32f));

    // Natural barb bundle & individual barb light-dark streaking + micro-barbule grain + warm rachis
    f_col *= lerp(0.68f, 1.26f, saturate(best_s.barb_ridge * 0.58f + best_s.barb_clump * 0.28f + micro_n * 0.14f));
    f_col  = lerp(f_col, quill_col, best_s.rachis * 0.78f);

    // Kajiya-Kay anisotropic sheen + subtle biological iridescence
    float3 T3    = normalize(float3(best_s.barb_dir2.x, best_s.barb_dir2.y, 0.14f * best_s.u_norm));
    float3 H_ref = normalize(float3(0.26f, 0.34f, 0.90f));
    float  kk    = fl_kajiya_kay_sheen(T3, H_ref, lerp(0.44f, 0.62f, 1.0f - v_g));
    float  nv_est = saturate(0.92f - abs(best_s.u_norm) * 0.44f - (1.0f - v_g) * 0.16f);
    float3 irid  = fl_iridescence_tint(nv_est, irid_amt);
    f_col += irid * (0.06f + 0.20f * dark_mix) * (0.35f + 0.65f * kk);
    f_col += float3(0.17f, 0.088f, 0.020f) * kk * (1.0f - dark_mix * 0.55f) * (0.40f + 0.60f * best_s.barb_ridge);

    float3 under_col = float3(0.016f, 0.008f, 0.004f);
    float3 alb = lerp(under_col, f_col, best_s.mask);
    alb *= lerp(0.84f, 1.15f, macro_n);

    // Deep Contact AO tucked under every overlapping free edge + root + vane splits + barb grooves
    float edge_ao  = 1.0f - overhang_shadow * 0.76f;
    float base_ao  = lerp(0.42f, 1.0f, smoothstep(0.04f, 0.46f, v_g));
    float barb_ao  = lerp(0.74f, 1.0f, best_s.barb_ridge);
    float split_ao = 1.0f - best_s.split_cut * 0.60f;
    float ao = saturate(edge_ao * base_ao * barb_ao * split_ao * lerp(0.38f, 1.0f, best_s.mask));
    float cavity = saturate(overhang_shadow * 0.78f + best_s.split_cut * 0.50f + (1.0f - best_s.barb_ridge) * 0.24f + (1.0f - best_s.mask) * 0.55f);

    // Keratin PBR roughness strictly [0.42, 0.68] dry, metallic == 0.0
    float rough = lerp(0.44f, 0.66f, saturate(0.38f + (1.0f - best_s.barb_ridge) * 0.34f + (1.0f - v_g) * 0.22f + overhang_shadow * 0.18f - best_s.rachis * 0.18f - kk * 0.08f));
    rough = clamp(rough + eco.dust * 0.04f - eco.wear * 0.03f, 0.42f, 0.68f);

    MaterialEvalOut o = mk_zero_eval_out();
    o.height_mm = h_mm;
    o.albedo    = alb;
    o.roughness = rough;
    o.metallic  = 0.0f;
    o.ao        = ao;
    o.cavity    = cavity;
    o.porosity  = 0.48f;
    mk_apply_porosity(o, eco.wetness);
    if (eco.wetness <= 1e-4f) o.roughness = clamp(o.roughness, 0.42f, 0.68f);
    return mk_clamp_pbr(o);
}

MaterialEvalOut evalFeatherLayered(float2 uv01, MaterialEcoTraits eco) {
    return fl_eval_core(uv01, float2(0.0f, 1.0f), eco, 0.55f);
}

MaterialEvalOut evalFeatherLayered(float2 uv01, uint seed) {
    return fl_eval_core(uv01, float2(0.0f, 1.0f), defaultFeatherLayeredEcoTraits(seed), 0.55f);
}

MaterialEvalOut evalFeatherLayeredFlow(float2 uv01, float2 flow_dir, uint seed, float iridescence_amt) {
    return fl_eval_core(uv01, flow_dir, defaultFeatherLayeredEcoTraits(seed), iridescence_amt);
}
