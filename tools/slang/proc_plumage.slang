// Bob 3D Procedural Avian Plumage (SH_PLUMAGE=13) & Sub-Millimeter Down (SH_DOWN=14)
// Evaluates in Rest-Pose Object-Space (pos_bind) with infinite resolution and 0 static PNGs.
// Isolated module (imports only `shared`) — compiles cleanly to both Metal MSL and Vulkan SPIR-V.
module proc_plumage;

import shared;

public static const uint SH_PLUMAGE = 24u;
public static const uint SH_DOWN = 25u;
public static const uint FLAG_PROC_CARD = 8u;
public static const uint FLAG_PROC_DOWN_SHELL = 16u;

public float pl_hash3(int64_t x, int64_t y, int64_t z) {
    uint64_t h = (uint64_t(x) * 73856093ull) ^ (uint64_t(y) * 19349663ull) ^ (uint64_t(z) * 83492791ull);
    h = (h ^ (h >> 33u)) * 0xff51afd7ed558ccdull;
    h = (h ^ (h >> 33u)) * 0xc4ceb9fe1a85ec53ull;
    return float((h ^ (h >> 33u)) & 0xFFFFFFull) * (1.0f / 16777216.0f);
}

public float4 pl_noise3(float3 p) {
    float3 cell = floor(p);
    float3 cc = clamp(cell, float3(-4.6e18f), float3(4.6e18f));
    int64_t cx = int64_t(cc.x), cy = int64_t(cc.y), cz = int64_t(cc.z);
    float3 t = p - cell;
    float3 f = t * t * (3.0f - 2.0f * t);
    float v000 = pl_hash3(cx, cy, cz);
    float v100 = pl_hash3(cx + 1, cy, cz);
    float v010 = pl_hash3(cx, cy + 1, cz);
    float v110 = pl_hash3(cx + 1, cy + 1, cz);
    float v001 = pl_hash3(cx, cy, cz + 1);
    float v101 = pl_hash3(cx + 1, cy, cz + 1);
    float v011 = pl_hash3(cx, cy + 1, cz + 1);
    float v111 = pl_hash3(cx + 1, cy + 1, cz + 1);
    float3 k = float3(v100, v010, v001) - v000;
    float xy = v110 - v010 - k.x;
    float yz = v011 - v001 - k.y;
    float zx = v101 - v001 - k.x;
    float xyz = v111 - v011 - v101 + v001 - xy;
    float value = v000 + dot(k, f) + xy * f.x * f.y + yz * f.y * f.z + zx * f.z * f.x + xyz * f.x * f.y * f.z;
    float3 grad = k + float3(xy * f.y + zx * f.z, xy * f.x + yz * f.z, yz * f.y + zx * f.x)
                    + xyz * f.yzx * f.zxy;
    return float4(6.0f * t * (1.0f - t) * grad, value);
}

public float pl_fbm3(float3 q, uint octaves) {
    float acc = 0.0f, amp = 0.5f;
    for (uint i = 0u; i < octaves; ++i) {
        acc += pl_noise3(q).w * amp;
        q = q * 2.03f + float3(1.7f, 9.2f, 3.1f);
        amp *= 0.5f;
    }
    return acc / (1.0f - 2.0f * amp);
}

public float pl_height_blend(float h1, float h2, float mask, float depth) {
    float a1 = h1 + (1.0f - mask);
    float a2 = h2 + mask;
    float ma = max(a1, a2) - max(depth, 1e-4f);
    float b1 = max(a1 - ma, 0.0f);
    float b2 = max(a2 - ma, 0.0f);
    return b2 / max(b1 + b2, 1e-6f);
}

// Whiteout/RNM tangent-frame normal perturbation (never linear lerp flattening).
public float3 pl_rnm_perturb(float3 n_surf, float3 t_vec, float3 b_vec, float2 dh, float strength) {
    float3 n_det = unit(float3(-dh.x * strength, -dh.y * strength, 1.0f));
    return unit(t_vec * n_det.x + b_vec * n_det.y + n_surf * n_det.z);
}

struct FeatherCell {
    float height;
    float barbs;
    float rachis;
    float edge_rim;
    float cell_id;
    float2 dh;
};

// Evaluates staggered imbricated roof-shingle feather cells + fine angled barbs + central rachis.
static FeatherCell eval_feather_grid(float2 uv, float barb_freq, float warp_v) {
    FeatherCell best;
    best.height = 0.0f; best.barbs = 0.5f; best.rachis = 0.0f;
    best.edge_rim = 0.0f; best.cell_id = 0.5f; best.dh = float2(0.0f);
    float best_score = -1.0f;
    float2 base_cell = floor(uv);
    for (int ry = -1; ry <= 0; ++ry) {
        int64_t cy = int64_t(base_cell.y) + int64_t(ry);
        float stagger = float(cy & 1ll) * 0.5f;
        float ux = uv.x + stagger;
        int64_t cx0 = int64_t(floor(ux));
        for (int rx = -1; rx <= 1; ++rx) {
            int64_t cx = cx0 + int64_t(rx);
            float h0 = pl_hash3(cx, cy, 17);
            float h1 = pl_hash3(cx, cy, 31);
            float h2 = pl_hash3(cx, cy, 47);
            float lu = ux - (float(cx) + 0.5f + (h0 - 0.5f) * 0.16f);
            float lv = (uv.y - (float(cy) + (h1 - 0.5f) * 0.14f)) / (1.35f + 0.25f * h2);
            if (lv < 0.0f || lv > 1.08f) continue;
            float width_profile = max(0.54f * (1.0f - 0.52f * lv * lv) * smoothstep(0.0f, 0.14f, lv), 0.04f);
            float au = abs(lu) / width_profile;
            float tip_mask = smoothstep(1.04f, 0.72f, lv);
            float vane = smoothstep(1.05f, 0.58f, au) * smoothstep(0.0f, 0.12f, lv) * tip_mask;
            if (vane <= 1e-4f) continue;

            float rachis = exp(-lu * lu * 240.0f) * (1.0f - 0.45f * lv) * vane;
            float b_phase = (abs(lu) * 1.18f - lv * 0.82f) * barb_freq + warp_v * 3.2f + h0 * 6.283f;
            float s_b = sin(b_phase);
            float c_b = cos(b_phase);
            float barbs = 0.5f + 0.5f * s_b;
            float notch = smoothstep(0.65f, 1.02f, au) * (0.35f + 0.65f * barbs);
            float h_val = saturate((0.42f + 0.46f * lv + 0.12f * barbs + 0.20f * rachis - 0.18f * notch) * vane);
            // Overlapping shingle order: later rows (higher cy) overlap earlier rows smoothly.
            float score = h_val + float(ry) * 0.22f + 0.08f * h2;
            if (score > best_score) {
                best_score = score;
                best.height = h_val;
                best.barbs = barbs;
                best.rachis = rachis;
                best.edge_rim = smoothstep(0.55f, 0.96f, max(au, lv * 0.96f)) * vane;
                best.cell_id = h0;
                float sgn_u = lu >= 0.0f ? 1.0f : -1.0f;
                float d_barb_u = c_b * sgn_u * 1.18f * 0.28f * vane;
                float d_barb_v = -c_b * 0.82f * 0.24f * vane;
                float d_rachis_u = -lu * 480.0f * rachis * 0.04f;
                float d_dome_u = -lu * 0.58f * vane;
                float d_dome_v = (0.35f - 0.60f * lv) * vane;
                best.dh = float2(d_barb_u + d_rachis_u + d_dome_u, d_barb_v + d_dome_v);
            }
        }
    }
    return best;
}

// SH_PLUMAGE (13): 3D imbricated micro-feathers + continuous height_blend across anatomical tracts.
public void eval_plumage_3d(RawMat m, float3 local, inout float3 n, float fp, Sheet sheet,
                            inout Mat o_mat) {
    float scale = max(m.secondary.w, 4.0f);
    float bump = max(m.pattern.y, 0.0f);
    float tract_mode = m.pattern.z;
    float half_h = max(m.tex.w, 1e-4f);
    float hz = saturate(0.5f + 0.5f * local.z / half_h);
    float hy = local.y / half_h;
    bool is_card = (m.images.w & FLAG_PROC_CARD) != 0u;

    // Anatomical flow vector: more vertical on upper neck/hackles, swept back-down on torso.
    float neck_w = smoothstep(0.46f, 0.72f, hz) * smoothstep(0.32f, -0.05f, hy);
    float3 flow_dir = unit(lerp(float3(0.0f, 0.74f, -0.67f), float3(0.0f, 0.26f, -0.965f), neck_w));
    float3 f_proj = flow_dir - n * dot(flow_dir, n);
    float3 t_flow = dot(f_proj, f_proj) > 1e-6f ? unit(f_proj) : unit(cross(n, float3(1.0f, 0.0f, 0.0f)));
    float3 b_side = unit(cross(n, t_flow));
    if (is_card && sheet.at.z > 0.0f) {
        t_flow = unit_or_z(sheet.v);
        b_side = unit_or_z(sheet.u);
    }

    float local_scale = scale * lerp(1.0f, 2.5f, smoothstep(0.70f, 0.92f, hz));
    float warp_n = pl_fbm3(local * (local_scale * 0.35f) + float3(3.1f, 7.4f, 1.9f), 3u) - 0.5f;
    float fine_n = pl_fbm3(local * (local_scale * 1.4f) + float3(9.2f, 2.7f, 5.3f), 2u);
    bool is_lock = (tract_mode <= 0.5f) || (tract_mode >= 2.5f);
    FeatherCell fc;
    if (is_lock) {
        // Fine parallel silky barb striations for sculpted 3D plumes (ZERO miniature shingle tiling!).
        float b_ph = (dot(local, b_side) * 4.6f - dot(local, t_flow) * 2.2f) * local_scale + warp_n * 3.0f;
        float sb = sin(b_ph), cb = cos(b_ph);
        fc.barbs = 0.5f + 0.5f * sb;
        fc.height = saturate(0.32f + 0.44f * fine_n + 0.24f * fc.barbs);
        fc.rachis = 0.0f;
        fc.edge_rim = smoothstep(0.55f, 0.95f, fine_n);
        fc.cell_id = fine_n;
        fc.dh = float2(cb * 0.22f, -cb * 0.10f);
    } else if (is_card && sheet.at.z > 0.0f) {
        float2 cuv = float2((sheet.at.x - 0.5f) * 2.2f, sheet.at.y * 1.4f);
        fc = eval_feather_grid(cuv, 46.0f, warp_n * 0.4f);
    } else {
        float v_stretch = lerp(0.68f, 0.36f, neck_w);
        float v_along = (local.y * 0.72f - local.z * 0.69f) * local_scale * v_stretch + warp_n * 0.20f;
        float u_dorsal = local.x * local_scale + warp_n * 0.16f;
        float u_lateral = (local.z * 0.72f + local.y * 0.69f) * local_scale + warp_n * 0.16f;
        FeatherCell fc_d = eval_feather_grid(float2(u_dorsal, v_along), 76.0f, warp_n);
        FeatherCell fc_l = eval_feather_grid(float2(u_lateral, v_along), 76.0f, warp_n);
        float side_w = smoothstep(0.32f, 0.76f, abs(n.x));
        float blend = pl_height_blend(fc_d.height, fc_l.height, side_w, 0.18f);
        fc.height = lerp(fc_d.height, fc_l.height, blend);
        fc.barbs = lerp(fc_d.barbs, fc_l.barbs, blend);
        fc.rachis = lerp(fc_d.rachis, fc_l.rachis, blend);
        fc.edge_rim = lerp(fc_d.edge_rim, fc_l.edge_rim, blend);
        fc.cell_id = lerp(fc_d.cell_id, fc_l.cell_id, blend);
        fc.dh = lerp(fc_d.dh, fc_l.dh, blend);
    }

    float3 col = lerp(m.color.xyz, m.secondary.xyz, saturate(0.18f + 0.56f * fc.height + 0.26f * fc.edge_rim));
    float face_mask = 0.0f;
    float irid_rough = 0.0f;
    float4 pap0 = pl_noise3(local * 920.0f);
    float4 pap1 = pl_noise3(local * 1840.0f + float3(5.3f, 2.1f, 8.7f));
    float pap_h = smoothstep(0.22f, 0.80f, 0.56f * pap0.w + 0.44f * pap1.w);
    float3 pap_g = pap0.xyz * 0.25f + pap1.xyz * 0.35f;
    if (tract_mode > 0.5f && tract_mode < 1.5f) {
        // Rooster continuous anatomical height_blend (Naturalist Medieval PBR matched 1:1 to ref_rooster_adult.jpg).
        float3 c_breast = lerp(lerp(float3(0.006f, 0.007f, 0.009f), float3(0.020f, 0.022f, 0.026f), fc.height), float3(0.072f, 0.028f, 0.008f), fc.edge_rim * 0.42f);
        float3 c_back = lerp(float3(0.036f, 0.007f, 0.002f), float3(0.165f, 0.038f, 0.006f), saturate(fc.height + 0.16f * fc.edge_rim));
        float3 c_hackle = lerp(float3(0.125f, 0.036f, 0.004f), float3(0.460f, 0.175f, 0.016f), saturate(0.20f + 0.58f * fc.barbs + 0.22f * fc.rachis));
        float m_back = smoothstep(-0.06f, 0.34f, hy + warp_n * 0.18f) * smoothstep(0.24f, 0.50f, hz + warp_n * 0.12f);
        float m_hackle = smoothstep(0.40f, 0.64f, hz + warp_n * 0.16f) * smoothstep(0.28f, -0.08f, hy + warp_n * 0.18f);
        float m_wing = smoothstep(0.44f, 0.54f, abs(local.x) / half_h) * smoothstep(0.26f, 0.38f, hz);
        face_mask = smoothstep(0.81f, 0.87f, hz) * smoothstep(0.95f, 0.90f, hz) * smoothstep(-0.68f, -0.78f, hy);
        col = lerp(c_breast, c_back, pl_height_blend(fc.height, fc.height * 0.95f + 0.08f, max(m_back, m_wing), 0.22f));
        col = lerp(col, c_hackle, pl_height_blend(fc.height, fc.height + 0.14f, max(m_hackle, m_back * smoothstep(0.12f, 0.38f, hy)), 0.20f));
        col = lerp(col, c_hackle * 0.88f, pl_height_blend(fc.height, fc.height + 0.08f, smoothstep(0.74f, 0.88f, hz + warp_n * 0.08f), 0.18f));
        col = lerp(col, lerp(float3(0.240f, 0.014f, 0.014f), float3(0.540f, 0.032f, 0.028f), pap_h), face_mask);
    } else if (tract_mode >= 1.5f && tract_mode < 2.5f) {
        // Hen continuous anatomical height_blend (rich dark chestnut-cinnamon).
        float3 c_torso = lerp(float3(0.048f, 0.014f, 0.005f), float3(0.175f, 0.058f, 0.016f), saturate(fc.height * 0.85f + 0.20f * fc.edge_rim));
        float3 c_neck = lerp(float3(0.062f, 0.018f, 0.005f), float3(0.24f, 0.085f, 0.022f), saturate(0.25f + 0.52f * fc.barbs + 0.20f * fc.rachis));
        float3 c_belly = lerp(float3(0.065f, 0.022f, 0.007f), float3(0.19f, 0.072f, 0.024f), fc.height);
        face_mask = smoothstep(0.76f, 0.85f, hz) * smoothstep(-0.18f, -0.35f, hy) * 0.88f;
        col = lerp(c_torso, c_neck, pl_height_blend(fc.height, fc.height + 0.10f, smoothstep(0.48f, 0.74f, hz + warp_n * 0.16f), 0.22f));
        col = lerp(col, c_belly, pl_height_blend(fc.height, fc.height + 0.06f, smoothstep(0.34f, 0.14f, hz + warp_n * 0.14f), 0.24f));
        col = lerp(col, lerp(float3(0.055f, 0.0032f, 0.0034f), float3(0.15f, 0.0068f, 0.0065f), pap_h), face_mask);
    } else if (tract_mode >= 2.5f) {
        // 3=obsidian emerald-teal tail (matte dark outer edge), >=4=3-band rooster wing (mahogany bow + petrol-blue bar + cinnamon bay).
        bool is_wing = tract_mode >= 3.5f;
        float broad = saturate(0.15f + 0.85f * abs(n.x));
        float cos_i = saturate(0.30f + 0.52f * abs(is_wing ? n.x : n.z) + 0.16f * fc.barbs);
        float opd = 2.0f * 1.68f * (is_wing ? 464.0f : 520.0f) * sqrt(max(1.0f - (1.0f - cos_i * cos_i) / 2.8224f, 0.08f));
        float3 interf = 0.5f + 0.5f * cos((6.2831853f * opd) / float3(635.0f, 532.0f, 465.0f) + float3(0.55f, 0.05f, -0.45f));
        if (is_wing) {
            float m_bar = smoothstep(0.28f, 0.38f, hz + warp_n * 0.06f) * smoothstep(0.58f, 0.46f, hz + warp_n * 0.06f);
            col = lerp(col, float3(0.002f, 0.010f, 0.015f) + interf * float3(0.002f, 0.028f, 0.034f), m_bar);
            irid_rough = lerp(0.66f, 0.42f, m_bar);
        } else {
            col = (lerp(m.color.xyz, m.secondary.xyz, saturate(0.16f + 0.48f * fc.height)) + interf * float3(0.002f, 0.062f, 0.028f) * broad * (0.42f + 0.58f * fc.barbs)) * lerp(0.10f, 1.0f, broad);
            irid_rough = lerp(0.46f, 0.26f, broad);
        }
    }

    float root_ao = lerp(lerp(0.52f, 1.04f, saturate(fc.height * 0.85f + 0.15f * fine_n)), 0.74f + 0.26f * pap_h, face_mask);
    float cell_var = lerp(0.86f + 0.28f * fc.cell_id, 1.0f, face_mask);
    o_mat.base = col * (root_ao * cell_var);
    float base_r = irid_rough > 0.0f ? irid_rough : m.pbr.y;
    o_mat.rough = lerp(clamp(base_r + (0.5f - fc.barbs) * 0.10f - fc.rachis * 0.08f, 0.26f, 0.92f), 0.66f - 0.06f * pap_h, face_mask);
    o_mat.sheen = lerp(-max(m.finish.y, 0.06f), 0.0f, face_mask);
    o_mat.asp = lerp(0.66f, 1.0f, face_mask);
    o_mat.bt = t_flow;

    if (bump > 0.0f) {
        float aa = saturate(1.0f - fp * scale * 0.30f);
        float2 dh_pap = float2(dot(pap_g, b_side), dot(pap_g, t_flow)) * 0.42f;
        n = pl_rnm_perturb(n, b_side, t_flow, lerp(fc.dh, dh_pap, face_mask), bump * (is_lock ? 0.38f : 0.64f) * aa);
    }
}

// SH_DOWN (14): Infinite-resolution 3D sub-millimeter downy strand alpha (zero PNG atlas!).
public float eval_down_alpha(RawMat m, float3 local, float3 n, float hit_ao) {
    float shell_t = saturate((hit_ao - 0.54f) / 0.46f);
    float freq = clamp(m.secondary.w, 60.0f, 1400.0f);
    float h_len = m.pattern.y > 0.0f ? m.pattern.y : 0.0085f;
    float droop = max(m.pattern.z, 0.0f);
    float3 nu = unit_or_z(n);

    // Project shell point back to the host root surface with gentle combed-back body flow (no hedgehog spikes!).
    float3 flow_sweep = float3(0.0f, -0.45f, 0.22f) * (h_len * shell_t * shell_t * 0.9f);
    float3 p_root = local - nu * (h_len * shell_t) + float3(0.0f, 0.0f, droop * shell_t * shell_t) + flow_sweep;
    float clump = pl_fbm3(p_root * (freq * 0.10f) + float3(2.3f, 5.1f, 7.9f), 2u);
    float3 curl = (pl_noise3(p_root * (freq * 0.18f) + float3(1.1f, 8.4f, 3.7f)).xyz) * (0.20f * shell_t * shell_t);
    float3 pf = p_root * freq + curl;
    float3 bcell = floor(pf - 0.5f);
    float3 bc = clamp(bcell, float3(-4.6e18f), float3(4.6e18f));
    int64_t ix = int64_t(bc.x), iy = int64_t(bc.y), iz = int64_t(bc.z);

    float best_a = 0.0f;
    for (int dz = 0; dz <= 1; ++dz) {
        for (int dy = 0; dy <= 1; ++dy) {
            for (int dx = 0; dx <= 1; ++dx) {
                int64_t cx = ix + int64_t(dx), cy = iy + int64_t(dy), cz = iz + int64_t(dz);
                float r1 = pl_hash3(cx, cy, cz);
                float r2 = pl_hash3(cy + 19, cz + 7, cx + 31);
                float r3 = pl_hash3(cz + 43, cx + 11, cy + 59);
                float sh_len = clamp(0.30f + 0.70f * r3 + (clump - 0.5f) * 0.22f, 0.20f, 1.0f);
                if (shell_t >= sh_len) continue;
                float3 ctr = float3(float(cx), float(cy), float(cz)) + float3(0.18f + 0.64f * r1, 0.18f + 0.64f * r2, 0.18f + 0.64f * r3);
                float3 dv = pf - ctr;
                // Perpendicular distance to strand axis along host normal -> silky cylindrical fibers, never bubbles!
                float3 d_perp = dv - nu * dot(dv, nu);
                float dist = length(d_perp);
                float taper = pow(max(1.0f - shell_t / sh_len, 0.0f), 1.5f);
                float rad = (0.25f + 0.12f * r1) * taper;
                float a = smoothstep(rad + 0.09f, max(rad - 0.03f, 0.0f), dist);
                best_a = max(best_a, a);
            }
        }
    }
    return best_a;
}

// SH_DOWN (14): Warm golden root-to-tip downy shading + backlit softness (never grey/dirty AO!).
public void eval_down_3d(RawMat m, float3 local, inout float3 n, float fp, float hit_ao,
                         inout Mat o_mat, out float proc_alpha) {
    float shell_t = saturate((hit_ao - 0.54f) / 0.46f);
    float freq = clamp(m.secondary.w, 60.0f, 1400.0f);
    float micro = pl_fbm3(local * (freq * 0.35f) + float3(4.1f, 1.7f, 8.3f), 2u);
    float3 c_tip = m.color.xyz;
    float3 c_root = max3(m.secondary.xyz) > 1e-4f ? m.secondary.xyz : (c_tip * float3(0.80f, 0.64f, 0.34f));
    float3 base = lerp(c_root, c_tip, saturate(0.32f + 0.68f * shell_t + (micro - 0.5f) * 0.10f));
    // Warm golden root compensation so multiplying by s.ao (0.54..1.0) stays soft creamy-gold, never dark/grey.
    float3 warm_ao = lerp(float3(1.26f, 1.08f, 0.74f), float3(1.03f, 1.02f, 0.98f), shell_t);
    o_mat.base = base * warm_ao;
    o_mat.rough = clamp(m.pbr.y - 0.12f * shell_t + (micro - 0.5f) * 0.08f, 0.62f, 0.96f);
    o_mat.sheen = -max(m.finish.y, 0.18f);
    o_mat.asp = 0.78f;
    float3 t, b;
    onb(n, t, b);
    o_mat.bt = t;
    if (fp * freq < 0.8f) {
        float4 g = pl_noise3(local * (freq * 0.85f));
        n = pl_rnm_perturb(n, t, b, float2(dot(g.xyz, t), dot(g.xyz, b)), 0.14f * saturate(1.0f - fp * freq));
    }
    proc_alpha = ((m.images.w & FLAG_PROC_DOWN_SHELL) != 0u) ? eval_down_alpha(m, local, n, hit_ao) : 1.0f;
}
