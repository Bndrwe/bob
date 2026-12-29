// Aethera Procedural Material Surface Field — Canonical Contract & G0 Validation Fixtures.
// License: MIT (clean-room implementation; see research/surface-poc/docs/worker_a_surface_field.md).
// Targets: Metal MSL (macOS), Vulkan SPIR-V, D3D12 HLSL/DXIL (Windows). Zero external deps.
module surface_field;

public static const float SF_PI  = 3.14159265358979323846f;
public static const float SF_TAU = 6.28318530717958647692f;
public static const uint SF_SPACE_OBJECT = 0u, SF_SPACE_WORLD = 1u;
public static const uint SF_GRAD_ANALYTIC = 0u, SF_GRAD_FD_CENTRAL = 1u, SF_GRAD_FD_TETRA = 2u;
public static const uint SF_FIXTURE_FLAT = 0u, SF_FIXTURE_SLOPE = 1u, SF_FIXTURE_SINE = 2u, SF_FIXTURE_GROOVE = 3u, SF_FIXTURE_BRICK = 4u;

// Conservative metric displacement bounds in meters: h_min <= height_m <= h_max.
public struct SurfaceBounds {
    public float h_min;
    public float h_max;
};

// Frequency band thresholds (cycles/meter) and band-limiting weights.
public struct SurfaceBandSpec {
    public float macro_freq; // <= macro_freq -> macro band (e.g. 2.0 m^-1)
    public float meso_freq;  // <= meso_freq  -> meso band  (e.g. 50.0 m^-1)
    public float micro_freq; // >  meso_freq  -> micro band (e.g. 200.0 m^-1)
};

public struct SurfaceBands {
    public float h_macro;      // Macro height contribution (m)
    public float h_meso;       // Meso height contribution (m)
    public float h_micro;      // Micro height contribution (m)
    public float w_macro;      // Nyquist band weight [0, 1]
    public float w_meso;       // Nyquist band weight [0, 1]
    public float w_micro;      // Nyquist band weight [0, 1]
    public float filtered_var; // Attenuated sub-pixel height-gradient variance for Specular AA
};

// Semantic material masks driven directly by the surface field geometry.
public struct SurfaceMasks {
    public float mortar_mask; // [0, 1]: 1 = mortar/grout/recessed seam, 0 = primary solid
    public uint  grain_id;    // Deterministic per-cell / per-brick / per-grain ID
    public float cavity;      // [0, 1]: concavity / crevice AO mask
    public float edge_wear;   // [0, 1]: convex bevel / exposed corner wear mask
    public float moisture;    // [0, 1]: moisture / pooling mask
};

// Deterministic coordinate frame in object or world space (metric meters).
public struct SurfaceFrame {
    public float3 pos_m;     // Evaluation position in meters
    public float3 normal;    // Geometric unit surface normal N
    public float3 tangent;   // Deterministic unit tangent T
    public float3 bitangent; // Deterministic unit bitangent B = cross(N, T)
    public float  fp_m;      // Isotropic filter footprint in meters (0 = unfiltered)
    public uint   space;     // SF_SPACE_OBJECT or SF_SPACE_WORLD
    public uint   seed;      // Deterministic 32-bit PRNG seed
};

// Canonical SurfaceField evaluation output.
public struct SurfaceSample {
    public float         height_m; // Metric displacement in meters
    public float3        grad_h;   // Spatial height gradient (dh/dx, dh/dy, dh/dz) [m/m]
    public SurfaceBounds bounds;   // Conservative [h_min, h_max] in meters
    public SurfaceBands  bands;    // Macro / Meso / Micro decomposition & band weights
    public SurfaceMasks  masks;    // Semantic material masks
};

// Canonical reusable interface for all procedural surface fields.
public interface ISurfaceField {
    SurfaceBounds bounds();
    float eval_height(SurfaceFrame f);
    SurfaceSample eval_analytic(SurfaceFrame f);
};

// --- Deterministic PRNG & Math Primitives (PCG32, Duff 2017 ONB, C2 Quintic) ---

public uint sf_pcg(uint v) {
    uint s = v * 747796405u + 2891336453u;
    uint w = ((s >> ((s >> 28u) + 4u)) ^ s) * 277803737u;
    return (w >> 22u) ^ w;
}

public float sf_hash31(int3 p, uint seed) {
    uint h = sf_pcg(uint(p.x) ^ sf_pcg(uint(p.y) ^ sf_pcg(uint(p.z) ^ seed)));
    return float(h & 0x00FFFFFFu) * (1.0f / 16777216.0f);
}

public float sf_quintic(float t) {
    float x = saturate(t);
    return x * x * x * (x * (x * 6.0f - 15.0f) + 10.0f);
}

public float sf_quintic_deriv(float t) {
    if (t <= 0.0f || t >= 1.0f) return 0.0f;
    float x = t;
    return 30.0f * x * x * (x * (x - 2.0f) + 1.0f);
}

// Nyquist band-limiting weight w = smoothstep(0.5*fp, 2.0*fp, 1/freq).
public float sf_band_weight(float freq_inv_m, float fp_m) {
    return fp_m <= 1e-7f ? 1.0f : smoothstep(0.5f * fp_m, 2.0f * fp_m, 1.0f / max(freq_inv_m, 1e-5f));
}

// Duff et al. 2017 branchless orthonormal basis (JCGT 2017) — deterministic from N alone.
public SurfaceFrame sf_make_frame(float3 pos_m, float3 normal, uint space, uint seed, float fp_m) {
    float len2 = dot(normal, normal);
    float3 n = len2 > 1e-12f ? normal * rsqrt(len2) : float3(0.0f, 0.0f, 1.0f);
    float s = n.z >= 0.0f ? 1.0f : -1.0f;
    float a = -1.0f / (s + n.z);
    float b = n.x * n.y * a;
    float3 t = float3(1.0f + s * n.x * n.x * a, s * b, -s * n.x);
    float3 bt = float3(b, s + n.y * n.y * a, -n.y);
    SurfaceFrame f;
    f.pos_m = pos_m; f.normal = n; f.tangent = t; f.bitangent = bt;
    f.fp_m = max(fp_m, 0.0f); f.space = space; f.seed = seed;
    return f;
}

// Mikkelsen 2020 surface-gradient projection & perturbed normal.
public float3 sf_surface_gradient(float3 grad_h, float3 N) {
    return grad_h - dot(grad_h, N) * N;
}

public float3 sf_perturbed_normal(float3 grad_h, float3 N) {
    float3 n_out = N - sf_surface_gradient(grad_h, N);
    float l2 = dot(n_out, n_out);
    return l2 > 1e-12f ? n_out * rsqrt(l2) : N;
}

// C2 quintic 3D value noise in [-1, 1] with exact analytical gradient: float4(val, gx, gy, gz).
public float4 sf_vnoise_3d_signed(float3 p, uint seed) {
    float3 i = floor(p);
    float3 f = p - i;
    int3 ci = int3(int(i.x), int(i.y), int(i.z));
    float3 u = f * f * f * (f * (f * 6.0f - 15.0f) + 10.0f);
    float3 du = 30.0f * f * f * (f * (f - 2.0f) + 1.0f);
    float a = sf_hash31(ci + int3(0, 0, 0), seed), b = sf_hash31(ci + int3(1, 0, 0), seed);
    float c = sf_hash31(ci + int3(0, 1, 0), seed), d = sf_hash31(ci + int3(1, 1, 0), seed);
    float e = sf_hash31(ci + int3(0, 0, 1), seed), g = sf_hash31(ci + int3(1, 0, 1), seed);
    float h = sf_hash31(ci + int3(0, 1, 1), seed), k = sf_hash31(ci + int3(1, 1, 1), seed);
    float k0 = a, k1 = b - a, k2 = c - a, k3 = e - a;
    float k4 = a - b - c + d, k5 = a - c - e + h, k6 = a - b - e + g;
    float k7 = -a + b + c - d + e - g - h + k;
    float v01 = k0 + k1 * u.x + k2 * u.y + k3 * u.z
              + k4 * u.x * u.y + k5 * u.y * u.z + k6 * u.z * u.x + k7 * u.x * u.y * u.z;
    float3 g01 = du * float3(
        k1 + k4 * u.y + k6 * u.z + k7 * u.y * u.z,
        k2 + k5 * u.z + k4 * u.x + k7 * u.z * u.x,
        k3 + k6 * u.x + k5 * u.y + k7 * u.x * u.y
    );
    return float4(v01 * 2.0f - 1.0f, g01.x * 2.0f, g01.y * 2.0f, g01.z * 2.0f);
}

// Generic Central Finite Difference (6 taps) for any ISurfaceField.
public float3 sf_grad_fd_central<T : ISurfaceField>(T field, SurfaceFrame f, float eps) {
    float h = max(eps, 1e-6f), inv2h = 0.5f / h;
    SurfaceFrame fp = f, fm = f;
    fp.pos_m = f.pos_m + float3(h, 0.0f, 0.0f); fm.pos_m = f.pos_m - float3(h, 0.0f, 0.0f);
    float gx = (field.eval_height(fp) - field.eval_height(fm)) * inv2h;
    fp.pos_m = f.pos_m + float3(0.0f, h, 0.0f); fm.pos_m = f.pos_m - float3(0.0f, h, 0.0f);
    float gy = (field.eval_height(fp) - field.eval_height(fm)) * inv2h;
    fp.pos_m = f.pos_m + float3(0.0f, 0.0f, h); fm.pos_m = f.pos_m - float3(0.0f, 0.0f, h);
    float gz = (field.eval_height(fp) - field.eval_height(fm)) * inv2h;
    return float3(gx, gy, gz);
}

// Generic Tetrahedral Finite Difference (4 taps, Inigo Quilez) for any ISurfaceField.
public float3 sf_grad_fd_tetra<T : ISurfaceField>(T field, SurfaceFrame f, float eps) {
    float h = max(eps, 1e-6f);
    float3 k0 = float3(1.0f, -1.0f, -1.0f), k1 = float3(-1.0f, -1.0f, 1.0f);
    float3 k2 = float3(-1.0f, 1.0f, -1.0f), k3 = float3(1.0f, 1.0f, 1.0f);
    SurfaceFrame s = f;
    s.pos_m = f.pos_m + k0 * h; float h0 = field.eval_height(s);
    s.pos_m = f.pos_m + k1 * h; float h1 = field.eval_height(s);
    s.pos_m = f.pos_m + k2 * h; float h2 = field.eval_height(s);
    s.pos_m = f.pos_m + k3 * h; float h3 = field.eval_height(s);
    return (k0 * h0 + k1 * h1 + k2 * h2 + k3 * h3) / (4.0f * h);
}

static SurfaceSample sf_zero_sample(SurfaceBounds b) {
    SurfaceSample s;
    s.height_m = 0.0f;
    s.grad_h = float3(0.0f);
    s.bounds = b;
    s.bands.h_macro = 0.0f; s.bands.h_meso = 0.0f; s.bands.h_micro = 0.0f;
    s.bands.w_macro = 1.0f; s.bands.w_meso = 1.0f; s.bands.w_micro = 1.0f;
    s.bands.filtered_var = 0.0f;
    s.masks.mortar_mask = 0.0f; s.masks.grain_id = 0u;
    s.masks.cavity = 0.0f; s.masks.edge_wear = 0.0f; s.masks.moisture = 0.0f;
    return s;
}

// ============================================================================
// G0 FIXTURE 1: Flat zero-height surface (h = 0, grad = 0)
// ============================================================================
public struct FlatSurfaceField : ISurfaceField {
    public SurfaceBounds bounds() {
        SurfaceBounds b = { 0.0f, 0.0f };
        return b;
    }
    public float eval_height(SurfaceFrame f) { return 0.0f; }
    public SurfaceSample eval_analytic(SurfaceFrame f) {
        return sf_zero_sample(bounds());
    }
};

// ============================================================================
// G0 FIXTURE 2: Linear slope (exact analytical gradient match)
// ============================================================================
public struct LinearSlopeField : ISurfaceField {
    public float3 slope_vec;       // (dh/dx, dh/dy, dh/dz) in m/m
    public float  h0_m;            // Base height at origin in meters
    public float  domain_extent_m; // Conservative half-extent of evaluation domain (m)

    public SurfaceBounds bounds() {
        float span = (abs(slope_vec.x) + abs(slope_vec.y) + abs(slope_vec.z)) * domain_extent_m;
        SurfaceBounds b = { h0_m - span, h0_m + span };
        return b;
    }
    public float eval_height(SurfaceFrame f) {
        return h0_m + dot(slope_vec, f.pos_m);
    }
    public SurfaceSample eval_analytic(SurfaceFrame f) {
        SurfaceSample s = sf_zero_sample(bounds());
        s.height_m = eval_height(f);
        s.grad_h = slope_vec;
        s.bands.h_macro = s.height_m;
        return s;
    }
};

// ============================================================================
// G0 FIXTURE 3: Analytic sinusoidal wave (exact height + analytic vs FD + fp)
// ============================================================================
public struct SinusoidalWaveField : ISurfaceField {
    public float  amplitude_m; // Wave amplitude A in meters
    public float3 freq_inv_m;  // Spatial frequency vector (kx, ky, kz) in cycles/meter
    public float  phase_rad;   // Phase offset in radians

    public SurfaceBounds bounds() {
        float a = abs(amplitude_m);
        SurfaceBounds b = { -a, a };
        return b;
    }
    public float eval_height(SurfaceFrame f) {
        float k_len = length(freq_inv_m);
        float w = sf_band_weight(k_len, f.fp_m);
        float theta = SF_TAU * dot(freq_inv_m, f.pos_m) + phase_rad;
        return w * amplitude_m * sin(theta);
    }
    public SurfaceSample eval_analytic(SurfaceFrame f) {
        SurfaceSample s = sf_zero_sample(bounds());
        float k_len = length(freq_inv_m);
        float w = sf_band_weight(k_len, f.fp_m);
        float theta = SF_TAU * dot(freq_inv_m, f.pos_m) + phase_rad;
        float sv = sin(theta);
        float cv = cos(theta);
        s.height_m = w * amplitude_m * sv;
        s.grad_h = (w * amplitude_m * SF_TAU * cv) * freq_inv_m;
        s.bands.w_meso = w;
        s.bands.h_meso = s.height_m;
        float unfilt_slope = amplitude_m * SF_TAU * k_len;
        s.bands.filtered_var = 0.5f * unfilt_slope * unfilt_slope * (1.0f - w * w);
        s.masks.cavity = saturate(0.5f * (1.0f - sv) * w);
        s.masks.edge_wear = saturate(0.5f * (1.0f + sv) * w);
        return s;
    }
};

// ============================================================================
// G0 FIXTURE 4: Known-depth recessed groove (metric depth + C2 bevel)
// ============================================================================
public struct RecessedGrooveField : ISurfaceField {
    public float depth_m;      // Metric groove depth (> 0, recessed to -depth_m)
    public float half_width_m; // Outer half-width of groove (m)
    public float bevel_m;      // Smooth C2 bevel width (m), <= half_width_m
    public float center_x_m;   // Groove center along X (m)

    public SurfaceBounds bounds() {
        SurfaceBounds b = { -abs(depth_m), 0.0f };
        return b;
    }
    public float eval_height(SurfaceFrame f) {
        float dx = f.pos_m.x - center_x_m;
        float ax = abs(dx);
        float inner = max(half_width_m - bevel_m, 0.0f);
        float bw = max(bevel_m, 1e-6f);
        float t = saturate((ax - inner) / bw);
        float q = sf_quintic(t);
        return -abs(depth_m) * (1.0f - q);
    }
    public SurfaceSample eval_analytic(SurfaceFrame f) {
        SurfaceSample s = sf_zero_sample(bounds());
        float d = abs(depth_m);
        float dx = f.pos_m.x - center_x_m;
        float ax = abs(dx);
        float inner = max(half_width_m - bevel_m, 0.0f);
        float bw = max(bevel_m, 1e-6f);
        float raw_t = (ax - inner) / bw;
        float q = sf_quintic(raw_t);
        float dq = sf_quintic_deriv(raw_t);
        float sgn = dx >= 0.0f ? 1.0f : -1.0f;
        s.height_m = -d * (1.0f - q);
        s.grad_h = float3(sgn * (d / bw) * dq, 0.0f, 0.0f);
        s.bands.h_meso = s.height_m;
        s.masks.mortar_mask = 1.0f - q;
        s.masks.cavity = 1.0f - q;
        s.masks.edge_wear = saturate(4.0f * saturate(raw_t) * (1.0f - saturate(raw_t)));
        s.masks.moisture = s.masks.cavity * 0.85f;
        return s;
    }
};

// ============================================================================
// G0 FIXTURE 5: Rounded brick profile (continuous bevel + conservative bounds)
// ============================================================================
public struct RoundedBrickField : ISurfaceField {
    public float brick_w_m;      // Brick width along X (e.g. 0.215 m)
    public float brick_h_m;      // Brick height along Y (e.g. 0.065 m)
    public float mortar_w_m;     // Mortar joint width (e.g. 0.010 m)
    public float bevel_m;        // Continuous rounded bevel width (e.g. 0.005 m)
    public float mortar_depth_m; // Recessed mortar depth (e.g. 0.008 m)
    public float micro_amp_m;    // Band-limited micro grain amplitude (e.g. 0.0005 m)
    public float micro_freq_m;   // Micro grain spatial frequency (e.g. 120.0 m^-1)

    public SurfaceBounds bounds() {
        float md = abs(mortar_depth_m);
        float ma = abs(micro_amp_m);
        SurfaceBounds b = { -md - ma, ma };
        return b;
    }

    // Helper: signed distance to rounded brick core & exact analytical 2D gradient.
    void brick_sdf(float3 pos_m, uint seed, out float sdf, out float2 grad_xy, out uint grain_id) {
        float pitch_x = brick_w_m + mortar_w_m;
        float pitch_y = brick_h_m + mortar_w_m;
        float row_f = floor(pos_m.y / pitch_y);
        int row = int(row_f);
        float stagger = ((row & 1) != 0) ? (0.5f * pitch_x) : 0.0f;
        float sx = pos_m.x + stagger;
        float col_f = floor(sx / pitch_x);
        int col = int(col_f);
        grain_id = sf_pcg(uint(col) ^ sf_pcg(uint(row) ^ seed));

        float2 local_xy = float2(
            sx - (col_f + 0.5f) * pitch_x,
            pos_m.y - (row_f + 0.5f) * pitch_y
        );
        // Inner flat box half-extents (brick face minus bevel radius).
        float r = max(bevel_m, 1e-5f);
        float2 half_inner = max(float2(0.5f * brick_w_m - r, 0.5f * brick_h_m - r), float2(1e-5f));
        float2 q = abs(local_xy) - half_inner;
        float2 q_pos = max(q, float2(0.0f));
        float out_len = length(q_pos);
        float in_dist = min(max(q.x, q.y), 0.0f);
        sdf = out_len + in_dist;

        float2 sgn = float2(local_xy.x >= 0.0f ? 1.0f : -1.0f, local_xy.y >= 0.0f ? 1.0f : -1.0f);
        if (out_len > 1e-7f) {
            grad_xy = sgn * (q_pos / out_len);
        } else if (q.x > q.y) {
            grad_xy = float2(sgn.x, 0.0f);
        } else {
            grad_xy = float2(0.0f, sgn.y);
        }
    }

    public float eval_height(SurfaceFrame f) {
        float sdf; float2 g_xy; uint gid;
        brick_sdf(f.pos_m, f.seed, sdf, g_xy, gid);
        float r = max(bevel_m, 1e-5f);
        float t = saturate(sdf / r);
        float q = sf_quintic(t);
        float h_meso = -abs(mortar_depth_m) * q;
        float w_micro = sf_band_weight(micro_freq_m, f.fp_m);
        float h_micro = 0.0f;
        if (abs(micro_amp_m) > 1e-7f && w_micro > 1e-5f) {
            float4 n = sf_vnoise_3d_signed(f.pos_m * micro_freq_m, f.seed ^ 0xA511E9B3u);
            h_micro = w_micro * micro_amp_m * n.x;
        }
        return h_meso + h_micro;
    }

    public SurfaceSample eval_analytic(SurfaceFrame f) {
        SurfaceSample s = sf_zero_sample(bounds());
        float sdf; float2 g_xy; uint gid;
        brick_sdf(f.pos_m, f.seed, sdf, g_xy, gid);
        float r = max(bevel_m, 1e-5f);
        float raw_t = sdf / r;
        float q = sf_quintic(raw_t);
        float dq = sf_quintic_deriv(raw_t);
        float md = abs(mortar_depth_m);

        float h_meso = -md * q;
        float3 g_meso = float3((-md / r) * dq * g_xy.x, (-md / r) * dq * g_xy.y, 0.0f);

        float w_micro = sf_band_weight(micro_freq_m, f.fp_m);
        float h_micro = 0.0f;
        float3 g_micro = float3(0.0f);
        if (abs(micro_amp_m) > 1e-7f && w_micro > 1e-5f) {
            float4 n = sf_vnoise_3d_signed(f.pos_m * micro_freq_m, f.seed ^ 0xA511E9B3u);
            h_micro = w_micro * micro_amp_m * n.x;
            g_micro = (w_micro * micro_amp_m * micro_freq_m) * n.yzw;
        }

        s.height_m = h_meso + h_micro;
        s.grad_h = g_meso + g_micro;
        s.bands.h_meso = h_meso;
        s.bands.h_micro = h_micro;
        s.bands.w_micro = w_micro;
        float unfilt_g = abs(micro_amp_m) * micro_freq_m;
        s.bands.filtered_var = unfilt_g * unfilt_g * (1.0f - w_micro * w_micro);

        float t_clamped = saturate(raw_t);
        s.masks.mortar_mask = q;
        s.masks.grain_id = gid;
        s.masks.cavity = q;
        s.masks.edge_wear = saturate(4.0f * t_clamped * (1.0f - t_clamped));
        s.masks.moisture = saturate(q * 0.85f);
        return s;
    }
};

// ============================================================================
// G0 Validation & Benchmark Compute Entry Point (Metal MSL / SPIR-V / HLSL)
// ============================================================================
public struct G0DispatchParams {
    public uint count;
    public uint _pad0;
    public uint _pad1;
    public uint _pad2;
};

// 16-byte aligned cross-API POD (48 bytes): identical ABI on Metal, SPIR-V, D3D12, C++23.
public struct G0EvalInput {
    public float4 pos_fp; // xyz = pos_m, w = fp_m
    public uint4  meta;   // x = fixture_id, y = grad_mode, z = seed, w = space
    public float4 fd_cfg; // x = fd_eps, yzw = reserved
};

// 16-byte aligned cross-API POD (64 bytes): identical ABI on Metal, SPIR-V, D3D12, C++23.
public struct G0EvalOutput {
    public float4 height_bounds_var; // x = height_m, y = h_min, z = h_max, w = filtered_var
    public float4 grad_mortar;       // xyz = grad_h, w = mortar_mask
    public float4 normal_gid;        // xyz = perturbed_normal, w = asfloat(grain_id)
    public float4 masks_band;        // x = cavity, y = edge_wear, z = moisture, w = w_micro
};

static G0EvalOutput sf_eval_fixture<T : ISurfaceField>(T field, SurfaceFrame f, uint grad_mode, float fd_eps) {
    SurfaceSample s = field.eval_analytic(f);
    float3 g = s.grad_h;
    if (grad_mode == SF_GRAD_FD_CENTRAL) {
        g = sf_grad_fd_central(field, f, fd_eps);
    } else if (grad_mode == SF_GRAD_FD_TETRA) {
        g = sf_grad_fd_tetra(field, f, fd_eps);
    }
    float3 n_pert = sf_perturbed_normal(g, f.normal);
    G0EvalOutput o;
    o.height_bounds_var = float4(s.height_m, s.bounds.h_min, s.bounds.h_max, s.bands.filtered_var);
    o.grad_mortar       = float4(g.x, g.y, g.z, s.masks.mortar_mask);
    o.normal_gid        = float4(n_pert.x, n_pert.y, n_pert.z, asfloat(s.masks.grain_id));
    o.masks_band        = float4(s.masks.cavity, s.masks.edge_wear, s.masks.moisture, s.bands.w_micro);
    return o;
}

[shader("compute")]
[numthreads(64, 1, 1)]
public void cs_g0_eval(
    uint3 tid : SV_DispatchThreadID,
    ConstantBuffer<G0DispatchParams> params,
    StructuredBuffer<G0EvalInput> inputs,
    RWStructuredBuffer<G0EvalOutput> outputs
) {
    uint idx = tid.x;
    if (idx >= params.count) return;

    G0EvalInput inp = inputs[idx];
    SurfaceFrame f = sf_make_frame(inp.pos_fp.xyz, float3(0.0f, 0.0f, 1.0f), inp.meta.w, inp.meta.z, inp.pos_fp.w);

    if (inp.meta.x == SF_FIXTURE_FLAT) {
        FlatSurfaceField fld;
        outputs[idx] = sf_eval_fixture(fld, f, inp.meta.y, inp.fd_cfg.x);
    } else if (inp.meta.x == SF_FIXTURE_SLOPE) {
        LinearSlopeField fld = { float3(0.25f, -0.15f, 0.0f), 0.01f, 2.0f };
        outputs[idx] = sf_eval_fixture(fld, f, inp.meta.y, inp.fd_cfg.x);
    } else if (inp.meta.x == SF_FIXTURE_SINE) {
        SinusoidalWaveField fld = { 0.02f, float3(2.0f, 1.0f, 0.0f), 0.35f };
        outputs[idx] = sf_eval_fixture(fld, f, inp.meta.y, inp.fd_cfg.x);
    } else if (inp.meta.x == SF_FIXTURE_GROOVE) {
        RecessedGrooveField fld = { 0.008f, 0.015f, 0.004f, 0.0f };
        outputs[idx] = sf_eval_fixture(fld, f, inp.meta.y, inp.fd_cfg.x);
    } else {
        RoundedBrickField fld = { 0.215f, 0.065f, 0.010f, 0.005f, 0.008f, 0.0005f, 120.0f };
        outputs[idx] = sf_eval_fixture(fld, f, inp.meta.y, inp.fd_cfg.x);
    }
}
