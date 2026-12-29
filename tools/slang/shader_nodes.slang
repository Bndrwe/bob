// Bob Slang canonical procedural shader nodes (clean-room MIT).
// Real-time GPU-safe node library compatible with Blender Shader Nodes / MaterialX / Book of Shaders.
// Zero external dependencies; compiles standalone to Metal MSL and Vulkan SPIR-V.
module shader_nodes;

static const float SN_PI = 3.14159265358979323846f;
static const float SN_TAU = 6.28318530717958647692f;

public struct ShaderNodeOut {
    public float3 albedo;
    public float3 normal;
    public float roughness;
    public float metallic;
    public float ao;
    public float height;
};

static uint sn_pcg(uint v) {
    uint s = v * 747796405u + 2891336453u;
    uint w = ((s >> ((s >> 28u) + 4u)) ^ s) * 277803737u;
    return (w >> 22u) ^ w;
}

static float sn_hash21(int2 p, uint seed) {
    uint h = sn_pcg(uint(p.x) ^ sn_pcg(uint(p.y) ^ seed));
    return float(h & 0x00FFFFFFu) * (1.0f / 16777216.0f);
}

static float sn_hash31(int3 p, uint seed) {
    uint h = sn_pcg(uint(p.x) ^ sn_pcg(uint(p.y) ^ sn_pcg(uint(p.z) ^ seed)));
    return float(h & 0x00FFFFFFu) * (1.0f / 16777216.0f);
}

static float3 sn_hash33(int3 p, uint seed) {
    uint h0 = sn_pcg(uint(p.x) ^ sn_pcg(uint(p.y) ^ sn_pcg(uint(p.z) ^ seed)));
    uint h1 = sn_pcg(h0 ^ 0x9E3779B9u), h2 = sn_pcg(h1 ^ 0x85EBCA6Bu);
    return float3(float(h0 & 0x00FFFFFFu), float(h1 & 0x00FFFFFFu), float(h2 & 0x00FFFFFFu)) * (1.0f / 16777216.0f);
}

static bool sn_fin1(float x) { return (asuint(x) & 0x7F800000u) != 0x7F800000u; }
static bool sn_fin3(float3 v) { return sn_fin1(v.x) && sn_fin1(v.y) && sn_fin1(v.z); }

static float3 sn_safe_norm(float3 v, float3 fallback) {
    if (!sn_fin3(v)) return fallback;
    float l2 = dot(v, v);
    return (sn_fin1(l2) && l2 > 1e-12f) ? v * rsqrt(l2) : fallback;
}

static float sn_schlick_bias(float t, float b) {
    return t / (((1.0f / b) - 2.0f) * (1.0f - t) + 1.0f);
}

static float sn_overlay_ch(float a, float b) {
    return a < 0.5f ? (2.0f * a * b) : (1.0f - 2.0f * (1.0f - a) * (1.0f - b));
}

// C2 quintic 3D value noise with exact analytical gradient: float4(val in [0,1], dF/dx, dF/dy, dF/dz).
static float4 sn_vnoise_3d(float3 p, uint seed) {
    float3 i = floor(p), f = p - i;
    int3 ci = int3(int(i.x), int(i.y), int(i.z));
    float3 u = f * f * f * (f * (f * 6.0f - 15.0f) + 10.0f);
    float3 du = 30.0f * f * f * (f * (f - 2.0f) + 1.0f);
    float a = sn_hash31(ci + int3(0, 0, 0), seed), b = sn_hash31(ci + int3(1, 0, 0), seed);
    float c = sn_hash31(ci + int3(0, 1, 0), seed), d = sn_hash31(ci + int3(1, 1, 0), seed);
    float e = sn_hash31(ci + int3(0, 0, 1), seed), g = sn_hash31(ci + int3(1, 0, 1), seed);
    float h = sn_hash31(ci + int3(0, 1, 1), seed), k = sn_hash31(ci + int3(1, 1, 1), seed);
    float k0 = a, k1 = b - a, k2 = c - a, k3 = e - a;
    float k4 = a - b - c + d, k5 = a - c - e + h, k6 = a - b - e + g;
    float k7 = -a + b + c - d + e - g - h + k;
    float val = k0 + k1 * u.x + k2 * u.y + k3 * u.z
              + k4 * u.x * u.y + k5 * u.y * u.z + k6 * u.z * u.x + k7 * u.x * u.y * u.z;
    float3 grad = du * float3(
        k1 + k4 * u.y + k6 * u.z + k7 * u.y * u.z,
        k2 + k5 * u.z + k4 * u.x + k7 * u.z * u.x,
        k3 + k6 * u.x + k5 * u.y + k7 * u.x * u.y
    );
    return float4(val, grad.x, grad.y, grad.z);
}

// 1. 3D Point Mapping (Scale -> Euler XYZ -> Translate).
public float3 sn_mapping_3d(float3 p, float3 loc, float3 rot_rad, float3 scale) {
    float3 q = p * scale;
    float sx = sin(rot_rad.x), cx = cos(rot_rad.x);
    q = float3(q.x, cx * q.y - sx * q.z, sx * q.y + cx * q.z);
    float sy = sin(rot_rad.y), cy = cos(rot_rad.y);
    q = float3(cy * q.x + sy * q.z, q.y, -sy * q.x + cy * q.z);
    float sz = sin(rot_rad.z), cz = cos(rot_rad.z);
    return float3(cz * q.x - sz * q.y, sz * q.x + cz * q.y, q.z) + loc;
}

// 2. Map Range with zero-span guard and optional clamping.
public float sn_map_range(float v, float from_min, float from_max, float to_min, float to_max, bool clamp_out) {
    float span = from_max - from_min;
    float t = abs(span) > 1e-8f ? (v - from_min) / span : 0.0f;
    if (clamp_out) t = saturate(t);
    return lerp(to_min, to_max, t);
}

// 3. Shaping Bias & Gain (Schlick / Book of Shaders).
public float sn_shaping_bias_gain(float x, float bias, float gain) {
    float t = saturate(x);
    float b = clamp(bias, 1e-4f, 1.0f - 1e-4f);
    float g = clamp(gain, 1e-4f, 1.0f - 1e-4f);
    float y = sn_schlick_bias(t, b);
    return y < 0.5f
        ? 0.5f * sn_schlick_bias(2.0f * y, 1.0f - g)
        : 1.0f - 0.5f * sn_schlick_bias(2.0f - 2.0f * y, 1.0f - g);
}

// 4. Color Ramps (3-stop & 4-stop, ordered p0 <= p1 <= p2 [<= p3]).
public float3 sn_color_ramp_3(float t, float p0, float3 c0, float p1, float3 c1, float p2, float3 c2) {
    if (t <= p0) return c0;
    if (t >= p2) return c2;
    if (t <= p1) return lerp(c0, c1, saturate((t - p0) / max(p1 - p0, 1e-6f)));
    return lerp(c1, c2, saturate((t - p1) / max(p2 - p1, 1e-6f)));
}

public float3 sn_color_ramp_4(
    float t, float p0, float3 c0, float p1, float3 c1, float p2, float3 c2, float p3, float3 c3
) {
    if (t <= p0) return c0;
    if (t >= p3) return c3;
    if (t <= p1) return lerp(c0, c1, saturate((t - p0) / max(p1 - p0, 1e-6f)));
    if (t <= p2) return lerp(c1, c2, saturate((t - p1) / max(p2 - p1, 1e-6f)));
    return lerp(c2, c3, saturate((t - p2) / max(p3 - p2, 1e-6f)));
}

// 5. Mix Color (0=mix, 1=mul, 2=add, 3=overlay, 4=screen).
public float3 sn_mix_color(float3 a, float3 b, float fac, int mode) {
    float f = saturate(fac);
    float3 r = b;
    if (mode == 1) r = a * b;
    else if (mode == 2) r = a + b;
    else if (mode == 3) r = float3(sn_overlay_ch(a.x, b.x), sn_overlay_ch(a.y, b.y), sn_overlay_ch(a.z, b.z));
    else if (mode == 4) r = float3(1.0f) - (float3(1.0f) - a) * (float3(1.0f) - b);
    return lerp(a, r, f);
}

// 6. Nyquist Band-Limited 3D FBM Noise: float4(val in [0,1], analytical grad.xyz).
public float4 sn_noise_3d_fp(float3 p, float scale, float detail, float roughness, float distortion, float fp) {
    float f0 = abs(scale);
    if (f0 < 1e-6f) return float4(0.5f, 0.0f, 0.0f, 0.0f);
    float fp_s = max(fp, 0.0f), rough = clamp(roughness, 0.0f, 1.0f), det = clamp(detail, 0.0f, 11.0f);
    float3 q = p * f0;

    if (abs(distortion) > 1e-5f) {
        float nyq_d = saturate(1.0f - smoothstep(0.25f, 0.55f, fp_s * f0));
        if (nyq_d > 1e-4f) {
            float3 w = float3(
                sn_vnoise_3d(q + float3(13.7f, 0.0f, 0.0f), 0x1F123BB5u).x - 0.5f,
                sn_vnoise_3d(q + float3(0.0f, 29.3f, 0.0f), 0x5A827999u).x - 0.5f,
                sn_vnoise_3d(q + float3(0.0f, 0.0f, 47.1f), 0x6ED9EBA1u).x - 0.5f
            );
            q += w * (distortion * nyq_d * 2.0f);
        }
    }

    float acc_v = 0.0f, amp = 1.0f, freq = f0, norm = 0.0f;
    float3 acc_g = float3(0.0f), qp = q;
    int max_oct = int(ceil(det)) + 1;
    for (int i = 0; i < 12; ++i) {
        if (i >= max_oct) break;
        float w = amp * ((i == 0) ? 1.0f : saturate(det - float(i - 1)));
        float nyq = saturate(1.0f - smoothstep(0.25f, 0.55f, fp_s * freq));
        norm += w;
        if (nyq > 1e-4f && w > 1e-5f) {
            float4 n = sn_vnoise_3d(qp, 0x9E3779B9u + uint(i) * 1013u);
            acc_v += (n.x - 0.5f) * w * nyq;
            acc_g += n.yzw * (freq * w * nyq);
        }
        qp = qp * 2.0f + float3(17.13f, 31.41f, 47.73f);
        freq *= 2.0f;
        amp *= rough;
    }
    float inv_n = 1.0f / max(norm, 1e-6f);
    return float4(saturate(0.5f + acc_v * inv_n), acc_g * inv_n);
}

// 7. 3D Voronoi (0=F1, 1=SmoothF1, 2=DistanceToEdge) -> float4(dist, color_hash.rgb).
public float4 sn_voronoi_3d(float3 p, float scale, float randomness, int feature) {
    float3 q = p * max(abs(scale), 1e-6f);
    float3 ip = floor(q), fp = q - ip;
    int3 ci = int3(int(ip.x), int(ip.y), int(ip.z));
    float rnd = saturate(randomness);

    if (feature == 1) {
        const float k = 0.25f;
        float d_acc = 8.0f;
        float3 col_acc = float3(0.0f);
        for (int z = -1; z <= 1; ++z)
        for (int y = -1; y <= 1; ++y)
        for (int x = -1; x <= 1; ++x) {
            int3 cell = ci + int3(x, y, z);
            float3 jit = sn_hash33(cell, 0x243F6A88u);
            float d = length(float3(float(x), float(y), float(z)) + lerp(float3(0.5f), jit, rnd) - fp);
            float h = saturate(0.5f + 0.5f * (d_acc - d) / k);
            d_acc = lerp(d_acc, d, h) - k * h * (1.0f - h);
            col_acc = lerp(col_acc, jit, h);
        }
        return float4(max(d_acc, 0.0f), saturate(col_acc));
    }

    float min_d = 8.0f;
    float3 best_r = float3(0.0f), best_col = float3(0.0f);
    int3 best_cell = ci;
    for (int z = -1; z <= 1; ++z)
    for (int y = -1; y <= 1; ++y)
    for (int x = -1; x <= 1; ++x) {
        int3 cell = ci + int3(x, y, z);
        float3 jit = sn_hash33(cell, 0x243F6A88u);
        float3 r = float3(float(x), float(y), float(z)) + lerp(float3(0.5f), jit, rnd) - fp;
        float d2 = dot(r, r);
        if (d2 < min_d) { min_d = d2; best_r = r; best_col = jit; best_cell = cell; }
    }
    if (feature != 2) return float4(sqrt(max(min_d, 0.0f)), saturate(best_col));

    float edge_d = 8.0f;
    for (int z = -1; z <= 1; ++z)
    for (int y = -1; y <= 1; ++y)
    for (int x = -1; x <= 1; ++x) {
        int3 cell = ci + int3(x, y, z);
        if (cell.x == best_cell.x && cell.y == best_cell.y && cell.z == best_cell.z) continue;
        float3 jit = sn_hash33(cell, 0x243F6A88u);
        float3 r = float3(float(x), float(y), float(z)) + lerp(float3(0.5f), jit, rnd) - fp;
        float3 diff = r - best_r;
        float l2 = dot(diff, diff);
        if (l2 > 1e-8f) edge_d = min(edge_d, dot(0.5f * (best_r + r), diff * rsqrt(l2)));
    }
    return float4(max(edge_d, 0.0f), saturate(best_col));
}

// 8. 3D Wave (0=sin, 1=saw, 2=tri) -> float in [0,1].
public float sn_wave_3d(float3 p, float scale, float distortion, float detail, int profile) {
    float phase = p.x * scale * SN_TAU;
    if (abs(distortion) > 1e-5f) {
        float n = sn_noise_3d_fp(p, max(abs(scale), 1e-3f), detail, 0.5f, 0.0f, 0.0f).x;
        phase += distortion * (n - 0.5f) * 4.0f * SN_PI;
    }
    if (profile == 1) return frac(phase / SN_TAU);
    if (profile == 2) return 1.0f - abs(2.0f * frac(phase / SN_TAU) - 1.0f);
    return 0.5f + 0.5f * sin(phase);
}

// 9. 2D Brick -> float3(color_fac, mortar_mask, cell_hash) all in [0,1].
public float3 sn_brick_2d(float2 uv, float scale, float mortar_size, float mortar_smooth, float bias, float row_offset) {
    float s = max(abs(scale), 1e-6f);
    float2 st = float2(uv.x * s, uv.y * s * 2.0f);
    float row = floor(st.y);
    float odd = abs(row - 2.0f * floor(row * 0.5f));
    float2 buv = float2(st.x + odd * row_offset, st.y);
    int2 cell = int2(int(floor(buv.x)), int(row));
    float2 f = frac(buv);
    float edge_d = min(min(f.x, 1.0f - f.x), min(f.y, 1.0f - f.y) * 0.5f);
    float half_m = max(mortar_size * 0.5f, 0.0f);
    float mortar = half_m > 0.0f ? (1.0f - smoothstep(half_m, half_m + max(mortar_smooth, 1e-5f), edge_d)) : 0.0f;
    float ch = sn_hash21(cell, 0x517CC1B7u);
    return float3(saturate(ch + clamp(bias, -1.0f, 1.0f) * 0.5f), saturate(mortar), ch);
}

// 10. 2D SDF Primitives (0=circle, 1=box, 2=hex, 3=capsule).
public float sn_sdf_shape_2d(float2 uv, int kind, float r, float bevel) {
    float rad = max(r, 0.0f), bev = clamp(bevel, 0.0f, rad);
    if (kind == 1) {
        float2 q = abs(uv) - float2(rad - bev);
        return length(max(q, float2(0.0f))) + min(max(q.x, q.y), 0.0f) - bev;
    }
    if (kind == 2) {
        const float3 k = float3(-0.866025404f, 0.5f, 0.577350269f);
        float b = rad - bev;
        float2 q = abs(uv);
        q -= 2.0f * min(dot(k.xy, q), 0.0f) * k.xy;
        q -= float2(clamp(q.x, -k.z * b, k.z * b), b);
        return length(q) * (q.y < 0.0f ? -1.0f : 1.0f) - bev;
    }
    if (kind == 3) {
        float cr = bevel > 0.0f ? bev : 0.25f * rad;
        float hl = max(rad - cr, 0.0f);
        float2 q = float2(uv.x - clamp(uv.x, -hl, hl), uv.y);
        return length(q) - cr;
    }
    return length(uv) - rad;
}

// 11. Band-Limited 3D Domain Warp.
public float3 sn_domain_warp_3d(float3 p, float scale, float strength, float fp) {
    if (abs(strength) < 1e-6f) return p;
    float w0 = sn_noise_3d_fp(p, scale, 2.0f, 0.5f, 0.0f, fp).x - 0.5f;
    float w1 = sn_noise_3d_fp(p + float3(31.7f, 17.3f, 11.1f), scale, 2.0f, 0.5f, 0.0f, fp).x - 0.5f;
    float w2 = sn_noise_3d_fp(p + float3(13.9f, 47.2f, 29.4f), scale, 2.0f, 0.5f, 0.0f, fp).x - 0.5f;
    return p + float3(w0, w1, w2) * (2.0f * strength);
}

// 12. Shading Normal Safety Clamp & 3D Bump (dot(N,N_geo)>=0.25, dot(N,V)>=0.05).
public float3 sn_clamp_shading_normal(float3 N, float3 N_geo, float3 V) {
    float3 Ng = sn_safe_norm(N_geo, float3(0.0f, 0.0f, 1.0f));
    float3 Vn = sn_safe_norm(V, Ng);
    float3 Nn = sn_safe_norm(N, Ng);
    float d_ng = dot(Nn, Ng);
    if (d_ng < 0.25f) {
        float3 tang = Nn - d_ng * Ng;
        float t2 = dot(tang, tang);
        Nn = t2 > 1e-10f ? normalize(0.255f * Ng + 0.966941f * (tang * rsqrt(t2))) : Ng;
    }
    float d_nv = dot(Nn, Vn);
    if (d_nv < 0.05f) {
        float d_gv = dot(Ng, Vn);
        if (d_gv >= 0.05f) {
            float t = saturate((0.055f - d_nv) / max(d_gv - d_nv, 1e-5f));
            Nn = sn_safe_norm(lerp(Nn, Ng, t), Ng);
        } else {
            float3 tv = Vn - d_gv * Ng;
            float tv2 = dot(tv, tv);
            Nn = tv2 > 1e-10f ? normalize(0.255f * Ng + 0.966941f * (tv * rsqrt(tv2))) : Ng;
        }
    }
    return Nn;
}

public float3 sn_bump_3d(float3 N_geo, float3 V, float3 height_grad, float strength, float distance) {
    float3 Ng = sn_safe_norm(N_geo, float3(0.0f, 0.0f, 1.0f));
    float3 g = sn_fin3(height_grad) ? height_grad : float3(0.0f);
    float3 g_surf = g - dot(g, Ng) * Ng;
    float3 N_pert = sn_safe_norm(Ng - (clamp(strength, 0.0f, 1.0f) * distance) * g_surf, Ng);
    return sn_clamp_shading_normal(N_pert, Ng, V);
}

// 13. Height Blend -> physical weight in [0,1].
public float sn_height_blend(float hA, float hB, float mask, float contrast) {
    float m = saturate(mask);
    if (m <= 1e-6f) return 0.0f;
    if (m >= 1.0f - 1e-6f) return 1.0f;
    float c = max(contrast, 1e-4f);
    float a = hA + (1.0f - m), b = hB + m;
    float ma = max(a, b) - c;
    float wa = max(a - ma, 0.0f), wb = max(b - ma, 0.0f);
    return saturate(wb / max(wa + wb, 1e-6f));
}

// 14. Slope + Cavity Mask (Z-up Bob/Blender convention) -> float in [0,1].
public float sn_slope_cavity_mask(float3 N_world, float cavity, float slope_min, float slope_max, float cavity_weight) {
    float3 Nw = sn_safe_norm(N_world, float3(0.0f, 0.0f, 1.0f));
    float lo = min(slope_min, slope_max), hi = max(slope_min, slope_max);
    float slope = (hi - lo) > 1e-6f ? smoothstep(lo, hi, Nw.z) : (Nw.z >= lo ? 1.0f : 0.0f);
    return saturate(lerp(slope, saturate(cavity), saturate(cavity_weight)));
}

// 15. Principled Output Pack.
public ShaderNodeOut sn_principled_pack(
    float3 albedo, float3 normal, float roughness, float metallic, float ao, float height
) {
    ShaderNodeOut o;
    o.albedo = sn_fin3(albedo) ? clamp(albedo, float3(0.0f), float3(1.0f)) : float3(0.5f);
    o.normal = sn_safe_norm(normal, float3(0.0f, 0.0f, 1.0f));
    o.roughness = sn_fin1(roughness) ? saturate(roughness) : 0.5f;
    o.metallic = sn_fin1(metallic) ? saturate(metallic) : 0.0f;
    o.ao = sn_fin1(ao) ? saturate(ao) : 1.0f;
    o.height = sn_fin1(height) ? height : 0.0f;
    return o;
}
