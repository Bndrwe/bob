// Aethera Procedural Material Surface Research — Forest Floor Leaf Litter (F_v2 2048px)
// Photographic Temperate Forest Floor (0 PNGs, 100% MIT clean-room):
//   - Damp dark organic humus base (crumbs, mulch, rootlets, rough 0.62-0.78)
//   - 5-layer overlapping 3D oak/beech leaf litter (pressed damp 0.45-0.65 -> dry autumn 0.80-0.92)
//   - Gnarled bark twigs, slender pine needles, tiny earthy pebbles & Contact AO
//   - MaterialEcoTraits contract pluggable into biome_field.slang without hardcode.
// License: MIT / Apache-2.0. Zero external textures.

module forest_floor_leaf_litter;

public struct MaterialEcoTraits {
    public float soil_fertility, crevice_growth, root_tint_weight, moisture_bias;
};

public MaterialEcoTraits defaultForestFloorEcoTraits() {
    MaterialEcoTraits t;
    t.soil_fertility = 0.88; t.crevice_growth = 0.75; t.root_tint_weight = 0.65; t.moisture_bias = 0.62;
    return t;
}

public struct ForestFloorParams {
    public uint seed;
    public float leaf_scale_m, leaf_density, moisture, autumn_warmth, twig_density, grad_eps_m, _pad0;
};

public struct ForestFloorSample {
    public float height_m, roughness, metallic, _pad0;
    public float4 gradient_xyz_mag, albedo_linear, semantic_masks; // x=dry, y=damp, z=debris, w=ao
};

public ForestFloorParams defaultForestFloorParams(uint seed) {
    ForestFloorParams p;
    p.seed = seed; p.leaf_scale_m = 0.098; p.leaf_density = 0.94; p.moisture = 0.62;
    p.autumn_warmth = 0.85; p.twig_density = 0.72; p.grad_eps_m = 0.00028; p._pad0 = 0.0;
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

static float fbm3(float3 p, uint seed) {
    float v = 0.0, amp = 0.5;
    for (int i = 0; i < 3; ++i) {
        v += amp * gradNoise3D(p, seed + uint(i) * 37u);
        p = p * 2.09 + float3(11.3, 7.1, 5.7); amp *= 0.5;
    }
    return v;
}

static float ridgedFbm3(float3 p, uint seed) {
    float sum = 0.0, amp = 0.56, w = 1.0;
    for (int i = 0; i < 3; ++i) {
        float n = clamp(1.0 - abs(gradNoise3D(p, seed + uint(i) * 53u) * 1.65), 0.0, 1.0);
        n = n * n * w; w = clamp(n * 1.82, 0.14, 1.0); sum += n * amp;
        p = p * 2.13 + float3(6.1, 12.7, 3.9); amp *= 0.48;
    }
    return sum;
}

static float2 rot2(float2 v, float a) { float s = sin(a), c = cos(a); return float2(c * v.x - s * v.y, s * v.x + c * v.y); }

struct LeafHit {
    float height_m, priority, mask, contact_ao;
    float midrib, veins, edge_factor, tone_id, decay_id, blotch;
};

static void lerpLeafHit(inout LeafHit dst, float h, float mid, float vn, float ef, float tid, float did, float bl, float w) {
    dst.height_m = lerp(dst.height_m, h, w); dst.midrib = lerp(dst.midrib, mid, w);
    dst.veins = lerp(dst.veins, vn, w); dst.edge_factor = lerp(dst.edge_factor, ef, w);
    dst.tone_id = lerp(dst.tone_id, tid, w); dst.decay_id = lerp(dst.decay_id, did, w);
    dst.blotch = lerp(dst.blotch, bl, w);
}

static LeafHit evalOakLeafLayer(
    float3 p_m, float cell_m, float rot_angle, float base_lift_m,
    float curl_amp_m, float occ_prob, float clump_val, uint seed
) {
    float2 q = rot2(p_m.xy + float2(p_m.z * 0.53, -p_m.z * 0.41), rot_angle) / cell_m;
    int2 base = int2(floor(q));
    float2 fq = frac(q);
    LeafHit best;
    best.height_m = 0.0; best.priority = -1.0; best.mask = 0.0; best.contact_ao = 0.0;
    best.midrib = 0.0; best.veins = 0.0; best.edge_factor = 0.0;
    best.tone_id = 0.5; best.decay_id = 0.5; best.blotch = 0.0;
    float ao_acc = 0.0;

    for (int dy = -1; dy <= 1; ++dy) {
        for (int dx = -1; dx <= 1; ++dx) {
            int2 cell = base + int2(dx, dy);
            float3 r0 = hash3f(int3(cell.x, cell.y, 13), seed);
            float3 r1 = hash3f(int3(cell.x, cell.y, 47), seed + 131u);
            float3 r2 = hash3f(int3(cell.x, cell.y, 83), seed + 257u);
            if (r0.z > saturate(occ_prob * (0.14 + 1.38 * clump_val))) continue;

            float2 center = float2(dx, dy) + lerp(float2(0.04, 0.04), float2(0.96, 0.96), r0.xy);
            float2 loc = rot2(fq - center, r1.x * 6.2831853);
            float len_c = lerp(0.28, 0.68, r1.y), wid_c = len_c * lerp(0.42, 0.65, r1.z);
            float u = loc.x / max(len_c, 1e-4);
            float v = (loc.y - (r2.x - 0.5) * 0.35 * len_c * (u * u - 0.30)) / max(wid_c, 1e-4);
            if (u < -1.30 || u > 1.24 || abs(v) > 1.62) continue;

            float t_len = saturate((u + 1.0) * 0.5);
            float env = pow(saturate(sin(t_len * 3.14159265)), 0.70) * lerp(0.65, 1.18, smoothstep(0.06, 0.66, t_len));
            float is_oak = step(0.36, r2.z), lobe_freq = lerp(3.0, 4.6, r2.y);
            float asym_phase = (v >= 0.0) ? 0.0 : (0.48 + r2.x * 0.78);
            float oak_lobes = 0.76 + 0.30 * sin(t_len * lobe_freq * 6.2831853 + asym_phase - 1.1);
            float beech_ser = 0.94 + 0.07 * sin(t_len * 13.0 * 3.14159265 + asym_phase);
            float edge_crinkle = gradNoise3D(float3(u * 4.2 + r2.x * 11.0, v * 4.2 + r2.y * 11.0, r2.z * 7.0), seed + 401u) * 0.14;
            float bite = smoothstep(0.46, 0.78, gradNoise3D(float3(u * 2.4 + r1.x * 9.0, v * 2.4 + r1.y * 9.0, r2.y * 5.0), seed + 433u)) * 0.24;
            float half_w = max(env * lerp(beech_ser, oak_lobes, is_oak) + (edge_crinkle - bite) * env, 0.0);

            float sd_blade = max((abs(v) - half_w) / max(half_w + 0.38, 0.38), max(abs(u) - 1.0, 0.0) * 2.1);
            float sd_stem  = max(abs(v) - 0.030, max(-1.12 - u, u + 0.90) * 2.6);
            float sd = min(sd_blade, sd_stem);

            float ao_out = exp(-7.2 * max(sd, 0.0) * max(sd, 0.0)) * smoothstep(-0.005, 0.032, sd) * (1.0 - smoothstep(0.032, 0.34, sd));
            ao_acc = max(ao_acc, ao_out * 0.92);

            if (sd < 0.020) {
                float mask = 1.0 - smoothstep(-0.016, 0.016, sd);
                if (mask <= 0.001) continue;
                float mid_w = lerp(0.044, 0.014, t_len);
                float midrib = exp(-(v * v) / max(mid_w * mid_w, 1e-5)) * smoothstep(-1.16, -0.92, u) * smoothstep(0.96, 0.70, u);
                float v_abs = abs(v);
                float vein_coord = t_len * lerp(8.4, lobe_freq * 2.1, is_oak) - v_abs * 1.18;
                float veins = pow(saturate(1.0 - abs(frac(vein_coord) * 2.0 - 1.0)), 3.2)
                            * smoothstep(0.02, 0.11, v_abs) * smoothstep(1.0, 0.58, v_abs / max(half_w, 0.08)) * smoothstep(0.04, 0.14, t_len);
                float micro_retic = gradNoise3D(float3(p_m.xy * 260.0 + r2.xy * 17.0, r1.z * 9.0), seed + 479u);
                float leaf_fiber  = ridgedFbm3(float3(p_m.xy * 135.0 + r1.xy * 11.0, r2.z * 5.0), seed + 491u);

                float v_norm = saturate(v_abs / max(half_w, 0.12));
                float tilt   = (r0.x - 0.5) * u * 0.80 + (r0.y - 0.5) * v * 0.68;
                float vfold  = v_norm * lerp(0.45, 1.02, r2.y);
                float cup    = (v_norm * v_norm) * lerp(0.48, 1.24, r2.z) + (v_norm * v_norm * v_norm) * 0.48;
                float arch   = (1.0 - u * u) * 0.48;
                float crinkle = gradNoise3D(float3(p_m.xy * 66.0 + r1.xy * 13.0, r2.z * 7.0), seed + 509u) * 0.46
                              + (leaf_fiber - 0.45) * 0.32 + micro_retic * 0.09;
                float edge_bevel = smoothstep(0.018, -0.065, sd);
                float h_leaf = base_lift_m * (0.45 + 0.55 * edge_bevel)
                    + (tilt + vfold * 0.52 + cup * 0.64 + arch + crinkle) * curl_amp_m * (0.45 + 0.55 * edge_bevel)
                    + (midrib * 0.00088 + veins * 0.00044);

                float prio = r0.z + 0.001 * float(cell.x & 7) + 0.0001 * float(cell.y & 7);
                float blotch = fbm3(float3(p_m.xy * 34.0 + r1.xy * 19.0, r2.x * 11.0), seed + 547u)
                             + (leaf_fiber - 0.45) * 0.38 + (t_len - 0.5) * 0.32 + (v_norm - 0.4) * 0.24;
                float ef = smoothstep(-0.24, 0.02, sd), vn = veins + micro_retic * 0.24;

                if (best.mask <= 0.001) {
                    best.height_m = h_leaf; best.priority = prio; best.mask = mask;
                    best.midrib = midrib; best.veins = vn; best.edge_factor = ef;
                    best.tone_id = r2.x; best.decay_id = r2.y; best.blotch = blotch;
                } else if (prio > best.priority) {
                    lerpLeafHit(best, h_leaf, midrib, vn, ef, r2.x, r2.y, blotch, mask);
                    best.mask = saturate(best.mask + mask * (1.0 - best.mask));
                    if (mask > 0.5) best.priority = prio;
                } else {
                    float under_w = mask * (1.0 - best.mask);
                    if (under_w > 0.001) {
                        lerpLeafHit(best, h_leaf, midrib, vn, ef, r2.x, r2.y, blotch, under_w / max(best.mask + under_w, 1e-4));
                        best.mask = saturate(best.mask + under_w);
                    }
                }
            }
        }
    }
    best.contact_ao = saturate(ao_acc);
    return best;
}

struct DebrisHit { float height_m, mask, contact_ao, kind, shade; };

static DebrisHit evalDebrisLayer(float3 p_m, float twig_dens, uint seed) {
    DebrisHit best;
    best.height_m = -1.0; best.mask = 0.0; best.contact_ao = 0.0; best.kind = 0.0; best.shade = 0.5;
    float ao_acc = 0.0;

    // A. Gnarled broken micro-twigs (45-95 mm long, tapered 2.5-4.5 mm diameter)
    {
        float cell_m = 0.142;
        float2 q = rot2(p_m.xy, 0.61) / cell_m, fq = frac(q);
        int2 base = int2(floor(q));
        for (int dy = -1; dy <= 1; ++dy) for (int dx = -1; dx <= 1; ++dx) {
            int2 cell = base + int2(dx, dy);
            float3 r0 = hash3f(int3(cell.x, cell.y, 19), seed + 701u);
            float3 r1 = hash3f(int3(cell.x, cell.y, 61), seed + 757u);
            if (r0.z > 0.44 * twig_dens) continue;
            float2 loc = rot2(fq - (float2(dx, dy) + lerp(float2(0.12, 0.12), float2(0.88, 0.88), r0.xy)), r1.x * 6.2831853);
            float half_len = lerp(0.18, 0.38, r1.y), u_ax = loc.x / max(half_len, 1e-4);
            if (abs(u_ax) > 1.12) continue;
            float v_c = loc.y - (r0.x - 0.5) * 0.16 * (u_ax * u_ax)
                      + gradNoise3D(float3(u_ax * 3.4 + r1.x * 9.0, r1.y * 7.0, r0.x * 5.0), seed + 769u) * 0.048;
            float rad = lerp(0.010, 0.019, r1.z) * lerp(1.0, 0.54, saturate((u_ax + 1.0) * 0.5)) * (1.0 - 0.38 * smoothstep(0.80, 1.04, abs(u_ax)));
            float d_twig = max(max(abs(loc.x) - half_len, 0.0) * 1.5, abs(v_c) - rad);
            ao_acc = max(ao_acc, exp(-1100.0 * max(d_twig, 0.0) * max(d_twig, 0.0)) * smoothstep(0.0, 0.005, d_twig) * 0.78);
            if (d_twig < 0.004) {
                float t_cyl = saturate(1.0 - (v_c / max(rad, 1e-4)) * (v_c / max(rad, 1e-4)));
                float bark_stri = ridgedFbm3(float3(loc.x * 42.0, v_c * 260.0, r1.z * 9.0), seed + 787u);
                float h_t = 0.0048 + sqrt(t_cyl) * (rad * cell_m * 0.85) + (bark_stri - 0.45) * 0.00032;
                if (h_t > best.height_m) {
                    best.height_m = h_t; best.mask = 1.0 - smoothstep(-0.004, 0.004, d_twig);
                    best.kind = 0.0; best.shade = saturate(0.36 + sqrt(t_cyl) * 0.42 + (bark_stri - 0.45) * 0.50);
                }
            }
        }
    }
    // B. Slender pine needles (40-75 mm long, 0.9-1.4 mm wide)
    {
        float cell_m = 0.067;
        float2 q = rot2(p_m.xy + float2(0.031, -0.019), 1.93) / cell_m, fq = frac(q);
        int2 base = int2(floor(q));
        for (int dy = -1; dy <= 1; ++dy) for (int dx = -1; dx <= 1; ++dx) {
            int2 cell = base + int2(dx, dy);
            float3 r0 = hash3f(int3(cell.x, cell.y, 29), seed + 821u);
            float3 r1 = hash3f(int3(cell.x, cell.y, 73), seed + 859u);
            if (r0.z > 0.68 * twig_dens) continue;
            float2 loc = rot2(fq - (float2(dx, dy) + lerp(float2(0.10, 0.10), float2(0.90, 0.90), r0.xy)), r1.x * 6.2831853);
            float half_len = lerp(0.32, 0.54, r1.y), rad = lerp(0.006, 0.0095, r1.z);
            float v_c = loc.y - (r0.y - 0.5) * 0.06 * (loc.x * loc.x);
            float d_ndl = max(max(abs(loc.x) - half_len, 0.0) * 1.8, abs(v_c) - rad);
            ao_acc = max(ao_acc, exp(-2800.0 * max(d_ndl, 0.0) * max(d_ndl, 0.0)) * smoothstep(0.0, 0.003, d_ndl) * 0.50);
            if (d_ndl < 0.003) {
                float t_cyl = saturate(1.0 - (v_c / max(rad, 1e-4)) * (v_c / max(rad, 1e-4)));
                float h_n = 0.0052 + sqrt(t_cyl) * 0.00080;
                if (h_n > best.height_m) {
                    best.height_m = h_n; best.mask = 1.0 - smoothstep(-0.0025, 0.003, d_ndl);
                    best.kind = 1.0; best.shade = saturate(0.50 + r1.z * 0.36 + sqrt(t_cyl) * 0.25);
                }
            }
        }
    }
    // C. Tiny dark earthy pebbles (5-9 mm, embedded in humus)
    {
        float cell_m = 0.089;
        float2 q = rot2(p_m.xy + float2(-0.022, 0.037), 2.71) / cell_m, fq = frac(q);
        int2 base = int2(floor(q));
        for (int dy = -1; dy <= 1; ++dy) for (int dx = -1; dx <= 1; ++dx) {
            int2 cell = base + int2(dx, dy);
            float3 r0 = hash3f(int3(cell.x, cell.y, 41), seed + 907u);
            float3 r1 = hash3f(int3(cell.x, cell.y, 89), seed + 941u);
            if (r0.z > 0.16) continue;
            float2 loc = rot2(fq - (float2(dx, dy) + lerp(float2(0.15, 0.15), float2(0.85, 0.85), r0.xy)), r1.x * 6.2831853);
            loc.x /= lerp(1.12, 1.55, r1.y);
            float rad = lerp(0.028, 0.058, r1.z);
            float d_peb = length(loc) - rad + gradNoise3D(float3(loc * 28.0 + r1.xy * 7.0, r0.z * 5.0), seed + 977u) * 0.016;
            ao_acc = max(ao_acc, exp(-900.0 * max(d_peb, 0.0) * max(d_peb, 0.0)) * smoothstep(0.0, 0.005, d_peb) * 0.48);
            if (d_peb < 0.005) {
                float dome = saturate(1.0 - (length(loc) / max(rad, 1e-4)) * (length(loc) / max(rad, 1e-4)));
                float h_p = 0.0006 + pow(dome, 0.55) * 0.0014;
                if (h_p > best.height_m) {
                    best.height_m = h_p; best.mask = 1.0 - smoothstep(-0.005, 0.005, d_peb);
                    best.kind = 2.0; best.shade = saturate(0.28 + r1.z * 0.36 + dome * 0.18);
                }
            }
        }
    }
    best.contact_ao = saturate(ao_acc);
    return best;
}

struct ForestFloorInternal { float height_m; float3 albedo_linear; float roughness; float4 semantic_masks; };

static ForestFloorInternal evalForestFloorInternal(float3 p_m, ForestFloorParams params) {
    float lscale = max(params.leaf_scale_m, 0.035), ldens = saturate(params.leaf_density);
    float moist = saturate(params.moisture), warmth = saturate(params.autumn_warmth), tdens = saturate(params.twig_density);

    // 1. RICH DARK DAMP ORGANIC HUMUS + CRISP CRUMBS + MULCH + FINE ROOTLETS
    float3 warp = float3(
        fbm3(p_m * 1.8, params.seed + 11u),
        fbm3(p_m * 1.8 + float3(6.7, 3.9, 2.3), params.seed + 29u),
        fbm3(p_m * 1.8 + float3(2.9, 8.4, 5.1), params.seed + 43u)
    );
    float3 pw = p_m + warp * 0.072;
    float macro_swell = fbm3(pw * 2.1, params.seed + 67u);
    float meso_clod   = ridgedFbm3(pw * 21.0 + float3(4.1, 7.3, 1.8), params.seed + 97u);
    float micro_crumb = ridgedFbm3(p_m * 74.0 + warp * 0.65, params.seed + 127u);
    float mulch_flake = ridgedFbm3(p_m * 155.0 + float3(9.2, 1.4, 5.7), params.seed + 199u);
    float humus_grain = gradNoise3D(p_m * 245.0 + warp * 0.50, params.seed + 157u);
    float humus_silt  = gradNoise3D(p_m * 460.0 + float3(3.1, 7.9, 2.2), params.seed + 181u);

    float root_warp = fbm3(p_m * 9.5 + float3(1.7, 5.3, 3.1), params.seed + 211u);
    float root_band = 1.0 - abs(gradNoise3D(p_m * 24.0 + float3(root_warp * 1.4, -root_warp * 1.1, 0.0), params.seed + 229u) * 4.4);
    float root_mask = pow(saturate(root_band), 5.5) * smoothstep(-0.10, 0.28, fbm3(pw * 4.2, params.seed + 251u));
    float local_moist = saturate(moist + 0.30 * (-macro_swell) + 0.22 * fbm3(pw * 2.9 + float3(8.1, 2.4, 4.9), params.seed + 277u));
    float drift_a = saturate(0.55 + fbm3(pw * 1.9 + float3(11.4, 3.8, 6.2), params.seed + 293u) * 1.25);
    float drift_b = saturate(0.55 + fbm3(pw * 2.9 + float3(2.7, 14.1, 8.9), params.seed + 307u) * 1.20);

    float h_macro = -0.0036 + macro_swell * 0.0042;
    float h_humus = h_macro + (meso_clod - 0.45) * 0.0024 + (micro_crumb - 0.45) * 0.00125
        + (mulch_flake - 0.45) * 0.00068 + humus_grain * 0.00042 + humus_silt * 0.00016 + root_mask * 0.00115;

    // 2. FIVE MULTI-SCALE 3D LEAF LAYERS (irrational scales + domain warp -> 0 FFT tiling!)
    float3 pl = p_m + warp * 0.064;
    LeafHit L_shred = evalOakLeafLayer(pl + float3(-0.017, 0.041, 0.013), lscale * 0.33, 5.17, 0.0005, 0.0009, 0.80 * ldens, drift_b, params.seed + 269u);
    LeafHit L_damp  = evalOakLeafLayer(pl, lscale * 1.19, 0.23, 0.0010, 0.0014, 0.88 * ldens, drift_a, params.seed + 311u);
    LeafHit L_mid   = evalOakLeafLayer(pl + float3(0.043, -0.031, 0.011), lscale * 0.89, 1.37, 0.0021, 0.0023, 0.88 * ldens, drift_b, params.seed + 419u);
    LeafHit L_frag  = evalOakLeafLayer(pl + float3(0.021, 0.029, 0.017), lscale * 0.51, 3.89, 0.0029, 0.0019, 0.76 * ldens, drift_a, params.seed + 653u);
    LeafHit L_dry   = evalOakLeafLayer(pl + float3(-0.047, 0.037, -0.009), lscale * 0.74, 2.51, 0.0039, 0.0033, 0.86 * ldens, saturate(drift_b * 0.85 + 0.15), params.seed + 541u);
    DebrisHit deb   = evalDebrisLayer(pl, tdens, params.seed + 709u);

    float h_cur = h_humus, w_damp = 0.0, w_dry = 0.0, w_deb = 0.0, contact_ao = 0.0;
    float3 alb = lerp(float3(0.036, 0.023, 0.013), float3(0.010, 0.007, 0.004), saturate(local_moist * 0.88));
    alb = lerp(alb, float3(0.090, 0.052, 0.022), smoothstep(0.46, 0.84, mulch_flake) * 0.50);
    alb *= (1.0 + (meso_clod - 0.45) * 0.48 + (micro_crumb - 0.45) * 0.50 + humus_grain * 0.32 + humus_silt * 0.16);
    alb = lerp(alb, float3(0.080, 0.050, 0.028), root_mask * 0.76);
    float rough = clamp(lerp(0.76, 0.64, local_moist) + (micro_crumb - 0.45) * 0.05 + humus_grain * 0.04, 0.62, 0.78);

    // Layer 0: Crushed fine leaf shreds & decayed bark flakes (15-30 mm)
    if (L_shred.mask > 0.005) {
        float m = L_shred.mask;
        float3 c_sh = lerp(float3(0.055, 0.030, 0.014), float3(0.165, 0.088, 0.034), L_shred.tone_id)
                    * (0.82 + 0.30 * L_shred.veins + L_shred.blotch * 0.32);
        alb = lerp(alb, c_sh, m); rough = lerp(rough, clamp(lerp(0.74, 0.52, local_moist * 0.70), 0.48, 0.78), m);
        h_cur = lerp(h_cur, h_macro + L_shred.height_m, m); w_damp = max(w_damp, m * 0.65);
        contact_ao = max(contact_ao * (1.0 - m * 0.80), L_shred.contact_ao * (1.0 - m));
    } else { contact_ao = max(contact_ao, L_shred.contact_ao * 0.62); }

    // Layer 1: Pressed damp decaying leaves (wet sheen rough 0.45 - 0.65)
    if (L_damp.mask > 0.005) {
        float m = L_damp.mask;
        float3 c_damp = lerp(float3(0.030, 0.016, 0.008), float3(0.098, 0.046, 0.018), L_damp.tone_id)
                      * (0.80 + 0.42 * L_damp.midrib + 0.26 * L_damp.veins + L_damp.blotch * 0.36 - 0.12 * L_damp.edge_factor);
        float r_damp = clamp(lerp(0.62, 0.45, saturate(local_moist * 0.82 + L_damp.decay_id * 0.35)), 0.45, 0.65);
        alb = lerp(alb, c_damp, m); rough = lerp(rough, r_damp, m); h_cur = lerp(h_cur, h_macro + L_damp.height_m, m);
        w_damp = max(w_damp, m); contact_ao = max(contact_ao * (1.0 - m * 0.85), L_damp.contact_ao * (1.0 - m));
    } else { contact_ao = max(contact_ao, L_damp.contact_ao * 0.76); }

    // Layer 2: Mid-age mahogany/russet/chestnut leaves
    if (L_mid.mask > 0.005) {
        float m = L_mid.mask;
        float3 c_mid = lerp(float3(0.108, 0.044, 0.014), float3(0.315, 0.135, 0.036), L_mid.tone_id);
        c_mid = lerp(c_mid, float3(0.265, 0.090, 0.024), warmth * 0.44);
        float spots = smoothstep(0.24, 0.66, gradNoise3D(p_m * 115.0 + float3(L_mid.tone_id * 11.0, 3.0, 1.0), params.seed + 587u));
        c_mid *= (0.90 + 0.42 * L_mid.midrib + 0.28 * L_mid.veins + L_mid.blotch * 0.44 - 0.28 * spots - 0.08 * L_mid.edge_factor);
        float r_mid = clamp(lerp(0.80, 0.56, local_moist * 0.50 + L_mid.decay_id * 0.28), 0.55, 0.84);
        alb = lerp(alb, c_mid, m); rough = lerp(rough, r_mid, m); h_cur = lerp(h_cur, h_macro + L_mid.height_m, m);
        w_dry = max(w_dry, m * 0.65); w_damp = max(w_damp, m * 0.35);
        contact_ao = max(contact_ao * (1.0 - m * 0.90), L_mid.contact_ao * (1.0 - m));
    } else { contact_ao = max(contact_ao, L_mid.contact_ao * 0.88); }

    // Layer 2b: Smaller weathered leaf fragments
    if (L_frag.mask > 0.005) {
        float m = L_frag.mask;
        float3 c_fr = lerp(float3(0.138, 0.066, 0.024), float3(0.385, 0.205, 0.066), L_frag.tone_id)
                    * (0.88 + 0.36 * L_frag.midrib + 0.24 * L_frag.veins + L_frag.blotch * 0.38 - 0.08 * L_frag.edge_factor);
        alb = lerp(alb, c_fr, m); rough = lerp(rough, clamp(lerp(0.89, 0.72, local_moist * 0.36), 0.68, 0.91), m);
        h_cur = lerp(h_cur, h_macro + L_frag.height_m, m); w_dry = max(w_dry, m);
        contact_ao = max(contact_ao * (1.0 - m * 0.90), L_frag.contact_ao * (1.0 - m));
    } else { contact_ao = max(contact_ao, L_frag.contact_ao * 0.78); }

    // Layer 3: Upper dry autumn oak/beech leaves (rough 0.80 - 0.92)
    if (L_dry.mask > 0.005) {
        float m = L_dry.mask;
        float3 c_dry = lerp(float3(0.530, 0.175, 0.035), float3(0.740, 0.435, 0.118), saturate(L_dry.tone_id * 1.25));
        c_dry = lerp(c_dry, float3(0.680, 0.490, 0.240), smoothstep(0.55, 0.95, L_dry.decay_id) * 0.54);
        c_dry = lerp(c_dry * 0.82, c_dry, warmth);
        float spots = smoothstep(0.22, 0.64, gradNoise3D(p_m * 125.0 + float3(L_dry.tone_id * 13.0, 5.0, 2.0), params.seed + 619u));
        float dirt_speck = smoothstep(0.42, 0.78, humus_grain) * 0.22;
        c_dry *= (0.94 + 0.50 * L_dry.midrib + 0.36 * L_dry.veins + L_dry.blotch * 0.48 - 0.32 * spots - dirt_speck - 0.10 * L_dry.edge_factor);
        float r_dry = clamp(lerp(0.81, 0.92, saturate(0.48 + L_dry.decay_id * 0.44 - local_moist * 0.12)), 0.80, 0.92);
        alb = lerp(alb, c_dry, m); rough = lerp(rough, r_dry, m); h_cur = lerp(h_cur, h_macro + L_dry.height_m, m);
        w_dry = max(w_dry, m); contact_ao = max(contact_ao * (1.0 - m * 0.96), L_dry.contact_ao * (1.0 - m));
    } else { contact_ao = max(contact_ao, L_dry.contact_ao * 0.95); }

    // Layer 4: Gnarled twigs, slender pine needles & dark earthy pebbles
    if (deb.mask > 0.005) {
        float m = deb.mask * ((deb.kind >= 1.5) ? (1.0 - w_dry * 0.85) : 1.0);
        float3 c_deb = float3(0.260, 0.198, 0.138) * deb.shade;
        float r_deb = 0.85;
        if (deb.kind > 0.5 && deb.kind < 1.5) { c_deb = float3(0.480, 0.270, 0.095) * deb.shade; r_deb = 0.77; }
        else if (deb.kind >= 1.5) { c_deb = float3(0.082, 0.072, 0.062) * deb.shade; r_deb = 0.76; }
        alb = lerp(alb, c_deb, m); rough = lerp(rough, r_deb, m); h_cur = lerp(h_cur, h_macro + deb.height_m, m);
        w_deb = m; contact_ao = max(contact_ao * (1.0 - m * 0.92), deb.contact_ao * (1.0 - m));
    } else { contact_ao = max(contact_ao, deb.contact_ao * 0.78); }

    float cavity = saturate(contact_ao * 0.95 + smoothstep(0.10, -0.36, macro_swell) * 0.32);
    alb = clamp(alb * (1.0 - cavity * 0.86), float3(0.007, 0.005, 0.003), float3(0.86, 0.62, 0.32));
    rough = clamp(rough, 0.45, 0.92);

    ForestFloorInternal res;
    res.height_m = clamp(h_cur, -0.0085, 0.0085); res.albedo_linear = alb; res.roughness = rough;
    res.semantic_masks = float4(saturate(w_dry), saturate(w_damp), saturate(w_deb), cavity);
    return res;
}

public float evalForestFloorHeight(float3 p_m, ForestFloorParams params) { return evalForestFloorInternal(p_m, params).height_m; }

public ForestFloorSample evalForestFloor(float3 p_m, ForestFloorParams params) {
    ForestFloorInternal center = evalForestFloorInternal(p_m, params);
    float eps = max(params.grad_eps_m, 1e-5), inv2eps = 0.5 / eps;
    float3 grad = float3(
        evalForestFloorHeight(p_m + float3(eps, 0.0, 0.0), params) - evalForestFloorHeight(p_m - float3(eps, 0.0, 0.0), params),
        evalForestFloorHeight(p_m + float3(0.0, eps, 0.0), params) - evalForestFloorHeight(p_m - float3(0.0, eps, 0.0), params),
        evalForestFloorHeight(p_m + float3(0.0, 0.0, eps), params) - evalForestFloorHeight(p_m - float3(0.0, 0.0, eps), params)
    ) * inv2eps;
    ForestFloorSample s;
    s.height_m = center.height_m; s.roughness = center.roughness; s.metallic = 0.0; s._pad0 = 0.0;
    s.gradient_xyz_mag = float4(grad, length(grad)); s.albedo_linear = float4(center.albedo_linear, 1.0);
    s.semantic_masks = center.semantic_masks;
    return s;
}

[shader("compute")] [numthreads(1, 1, 1)]
public void evalForestFloorBatch(
    uint3 tid : SV_DispatchThreadID, uniform ForestFloorParams params,
    StructuredBuffer<float4> inPositions, RWStructuredBuffer<ForestFloorSample> outSamples)
{ outSamples[tid.x] = evalForestFloor(inPositions[tid.x].xyz, params); }

[shader("compute")] [numthreads(1, 1, 1)]
public void evalForestFloorEcoTraits(uint3 tid : SV_DispatchThreadID, RWStructuredBuffer<MaterialEcoTraits> outTraits)
{ if (tid.x == 0u) outTraits[0] = defaultForestFloorEcoTraits(); }
