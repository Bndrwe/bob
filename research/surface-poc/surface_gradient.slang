// =============================================================================
// Aethera Procedural Material Surface Research — Worker B
// Morten Mikkelsen Surface Gradient-Based Bump Mapping Framework (Slang)
// =============================================================================
// Targets: Metal MSL (macOS), Vulkan SPIR-V, D3D12 HLSL/DXIL (Windows)
// Zero external textures, zero external dependencies.
//
// Algorithm Licenses:
// - Surface Gradient-Based Bump Mapping Framework:
//     Morten S. Mikkelsen, "Surface Gradient-Based Bump Mapping Framework",
//     JCGT Vol. 9, No. 3, 2020 (public domain math / Unity SRP Core MIT).
// - Triplanar / Biplanar Surface Gradient Formulation:
//     Mikkelsen (2020) Sec. 4 & Inigo Quilez Biplanar Mapping (MIT).
// - Specular Anti-Aliasing (Toksvig / Kaplanyan-Tokuyoshi):
//     Michael Toksvig (2005, JGT), Yusuke Tokuyoshi & Anton Kaplanyan
//     (2019/2021, I3D / JCGT, MIT in Filament & Unity HDRP).
// =============================================================================

module surface_gradient;

public static const float SG_EPS = 1e-7f;
public static const float SG_MIN_NDOTNG = 0.25f;
public static const float SG_MIN_NDOTV = 0.05f;
// Guard margin above exact thresholds to survive fp32 rounding.
static const float SG_MIN_NDOTNG_SAFE = 0.2505f;
static const float SG_MIN_NDOTV_SAFE = 0.0505f;

// -----------------------------------------------------------------------------
// Data Structures
// -----------------------------------------------------------------------------

public struct SGTransform {
    public float3x3 model_to_world;   // M (linear part)
    public float3x3 world_to_model;   // M^-1
    public float3x3 inv_transpose;    // M^-T = cof(M) / det(M)
    public float3   world_origin;     // translation t
    public float    det_sign;         // +1.0 for right-handed, -1.0 for mirrored
};

public struct SGResolveResult {
    public float3 normal_world;       // Resolved unit shading normal
    public float3 surf_grad_world;    // Tangent-plane surface gradient in world space
    public float  roughness_aa;       // Specular-AA adjusted roughness
};

// -----------------------------------------------------------------------------
// Internal Safe Vector & Matrix Utilities
// -----------------------------------------------------------------------------

public float3 sg_safe_normalize(float3 v, float3 fallback) {
    float len2 = dot(v, v);
    if (!(len2 > SG_EPS * SG_EPS)) {
        return fallback;
    }
    return v * rsqrt(len2);
}

static float3 sg_sanitize_vec3(float3 v) {
    // Replace NaN/Inf components with 0 without relying on target-specific intrinsics.
    float3 z = float3(0.0f, 0.0f, 0.0f);
    bool3 bad = isnan(v) || isinf(v);
    return select(bad, z, v);
}

// Compute 3x3 determinant, inverse, and true inverse-transpose M^-T.
// Works for arbitrary invertible transforms including non-uniform scale and mirroring (det < 0).
public SGTransform sg_make_transform(float3x3 model_to_world, float3 world_origin) {
    SGTransform xf;
    xf.model_to_world = model_to_world;
    xf.world_origin = world_origin;

    // Rows of M: r0, r1, r2.
    float3 r0 = model_to_world[0];
    float3 r1 = model_to_world[1];
    float3 r2 = model_to_world[2];

    // Cofactor matrix rows: cof[i] = cross(r_{(i+1)%3}, r_{(i+2)%3}).
    float3 c0 = cross(r1, r2);
    float3 c1 = cross(r2, r0);
    float3 c2 = cross(r0, r1);

    float det = dot(r0, c0);
    xf.det_sign = det < 0.0f ? -1.0f : 1.0f;

    float safe_det = abs(det) > SG_EPS ? det : (xf.det_sign * SG_EPS);
    float inv_det = 1.0f / safe_det;

    // True inverse-transpose M^-T = cof(M) / det(M).
    // Preserves outward normal orientation even when det(M) < 0 (mirrored objects).
    xf.inv_transpose = float3x3(c0 * inv_det, c1 * inv_det, c2 * inv_det);
    xf.world_to_model = transpose(xf.inv_transpose);
    return xf;
}

// -----------------------------------------------------------------------------
// 1. Core Surface Gradient Projection (Mikkelsen 2020, Sec. 3.1)
// -----------------------------------------------------------------------------

// Projects an arbitrary 3D scalar field gradient onto the tangent plane of N.
// Guarantee: dot(result, N) == 0 (up to fp32 precision).
public float3 sg_from_3d_grad(float3 N, float3 grad_3d) {
    float3 Nn = sg_safe_normalize(N, float3(0.0f, 0.0f, 1.0f));
    float3 g = sg_sanitize_vec3(grad_3d);
    return g - dot(g, Nn) * Nn;
}

// Screen-space / parametric surface gradient from position and height derivatives
// (Mikkelsen 2020, Eq. 5-7). Automatically handles mirrored UV/screen handedness.
public float3 sg_from_height_derivs(float3 N, float3 dPdx, float3 dPdy, float dhdx, float dhdy) {
    float3 Nn = sg_safe_normalize(N, float3(0.0f, 0.0f, 1.0f));
    float3 r1 = cross(dPdy, Nn);
    float3 r2 = cross(Nn, dPdx);
    float det = dot(dPdx, r1);
    float sgn = det < 0.0f ? -1.0f : 1.0f;
    float denom = max(abs(det), SG_EPS);
    float3 sg = (sgn / denom) * (dhdx * r1 + dhdy * r2);
    return sg_from_3d_grad(Nn, sg);
}

// Convert a tangent-space normal (nx, ny, nz) into a surface gradient
// (Mikkelsen 2020, Sec. 3.3).
public float3 sg_from_tangent_normal(float3 N, float3 T, float3 B, float3 ts_normal) {
    float3 Nn = sg_safe_normalize(N, float3(0.0f, 0.0f, 1.0f));
    float nz = max(ts_normal.z, 1e-3f);
    float3 raw = -(ts_normal.x / nz) * T - (ts_normal.y / nz) * B;
    return sg_from_3d_grad(Nn, raw);
}

// -----------------------------------------------------------------------------
// 2. Linear Additive Normal Composition (Mikkelsen 2020, Sec. 3.4)
// -----------------------------------------------------------------------------
// Surface gradients form a linear vector space in the tangent plane T_p S.
// Multiple detail layers compose additively BEFORE a single resolve call.

public float3 sg_combine2(float3 sg_a, float w_a, float3 sg_b, float w_b) {
    return sg_a * w_a + sg_b * w_b;
}

public float3 sg_combine3(float3 sg_a, float w_a, float3 sg_b, float w_b, float3 sg_c, float w_c) {
    return sg_a * w_a + sg_b * w_b + sg_c * w_c;
}

public float3 sg_blend_lerp(float3 sg_a, float3 sg_b, float t) {
    return lerp(sg_a, sg_b, saturate(t));
}

// -----------------------------------------------------------------------------
// 3. Triplanar & Biplanar Surface Gradient (Mikkelsen 2020, Sec. 4)
// -----------------------------------------------------------------------------

// Smooth partition-of-unity triplanar weights (C^2+ continuous across N_i = 0).
public float3 sg_triplanar_weights(float3 N, float sharpness) {
    float k = max(sharpness, 1.0f);
    float3 an = abs(sg_safe_normalize(N, float3(0.0f, 0.0f, 1.0f)));
    float3 w = pow(max(an, float3(SG_EPS, SG_EPS, SG_EPS)), float3(k, k, k));
    float sum = w.x + w.y + w.z;
    return w / max(sum, SG_EPS);
}

// Analytic 2D procedural height field derivative (zero external textures).
// Returns (dh/du, dh/dv) of a multi-harmonic C^inf scalar field.
public float2 sg_analytic_2d_grad(float2 uv, float freq) {
    float f = max(freq, SG_EPS);
    float2 q = uv * f;
    // h(u, v) = 0.5 * sin(u) * cos(v) + 0.25 * sin(2.1*u + 0.7*v) + 0.15 * cos(1.3*u - 2.3*v)
    float s1 = sin(q.x), c1 = cos(q.x);
    float s2 = sin(q.y), c2 = cos(q.y);
    float p2 = 2.1f * q.x + 0.7f * q.y;
    float p3 = 1.3f * q.x - 2.3f * q.y;
    float c_p2 = cos(p2);
    float s_p3 = sin(p3);

    float dhdu = 0.5f * c1 * c2 + 0.25f * 2.1f * c_p2 - 0.15f * 1.3f * s_p3;
    float dhdv = -0.5f * s1 * s2 + 0.25f * 0.7f * c_p2 + 0.15f * 2.3f * s_p3;
    return float2(dhdu, dhdv) * f;
}

// Combine precomputed 2D planar derivatives into a seam-free 3D surface gradient:
//   d_yz = (dh_x/dy, dh_x/dz) on X-projection plane (y, z)
//   d_zx = (dh_y/dz, dh_y/dx) on Y-projection plane (z, x)
//   d_xy = (dh_z/dx, dh_z/dy) on Z-projection plane (x, y)
// Because derivatives live in ambient axes without sign(N_i) UV flips,
// there are zero projection discontinuities across N_i = 0 boundaries.
public float3 sg_from_triplanar_derivs(float3 N, float2 d_yz, float2 d_zx, float2 d_xy, float sharpness) {
    float3 Nn = sg_safe_normalize(N, float3(0.0f, 0.0f, 1.0f));
    float3 w = sg_triplanar_weights(Nn, sharpness);

    float3 gx = float3(0.0f,   d_yz.x, d_yz.y);
    float3 gy = float3(d_zx.y, 0.0f,   d_zx.x);
    float3 gz = float3(d_xy.x, d_xy.y, 0.0f);

    float3 g3d = w.x * gx + w.y * gy + w.z * gz;
    return sg_from_3d_grad(Nn, g3d);
}

// Self-contained procedural triplanar surface gradient (no external textures).
public float3 sg_from_triplanar(float3 p, float3 N, float freq, float sharpness) {
    float2 d_yz = sg_analytic_2d_grad(float2(p.y, p.z), freq);
    float2 d_zx = sg_analytic_2d_grad(float2(p.z, p.x), freq);
    float2 d_xy = sg_analytic_2d_grad(float2(p.x, p.y), freq);
    return sg_from_triplanar_derivs(N, d_yz, d_zx, d_xy, sharpness);
}

// Biplanar surface gradient (top-2 dominant axes of |N| with smooth vanishing
// weight at the 2nd/3rd axis crossover — 33% fewer evaluations, continuous).
public float3 sg_from_biplanar(float3 p, float3 N, float freq, float sharpness) {
    float3 Nn = sg_safe_normalize(N, float3(0.0f, 0.0f, 1.0f));
    float3 an = abs(Nn);

    // Identify major (ma), median (me), and minor (mi) axes: 0=X, 1=Y, 2=Z.
    int ma = (an.x >= an.y && an.x >= an.z) ? 0 : ((an.y >= an.z) ? 1 : 2);
    int mi = (an.x <= an.y && an.x <= an.z) ? 0 : ((an.y <= an.z) ? 1 : 2);
    int me = 3 - ma - mi;
    if (ma == mi) { ma = 0; me = 1; mi = 2; }

    float a_ma = (ma == 0) ? an.x : ((ma == 1) ? an.y : an.z);
    float a_me = (me == 0) ? an.x : ((me == 1) ? an.y : an.z);
    float a_mi = (mi == 0) ? an.x : ((mi == 1) ? an.y : an.z);

    // Subtract minor-axis floor so w_me -> 0 smoothly when a_me -> a_mi (no seam!).
    float k = max(sharpness, 1.0f);
    float w0 = pow(max(a_ma - a_mi, SG_EPS), k);
    float w1 = pow(max(a_me - a_mi, 0.0f), k);
    float wsum = max(w0 + w1, SG_EPS);
    w0 /= wsum;
    w1 /= wsum;

    float3 g_ma = float3(0.0f, 0.0f, 0.0f);
    if (ma == 0) {
        float2 d = sg_analytic_2d_grad(float2(p.y, p.z), freq);
        g_ma = float3(0.0f, d.x, d.y);
    } else if (ma == 1) {
        float2 d = sg_analytic_2d_grad(float2(p.z, p.x), freq);
        g_ma = float3(d.y, 0.0f, d.x);
    } else {
        float2 d = sg_analytic_2d_grad(float2(p.x, p.y), freq);
        g_ma = float3(d.x, d.y, 0.0f);
    }

    float3 g_me = float3(0.0f, 0.0f, 0.0f);
    if (me == 0) {
        float2 d = sg_analytic_2d_grad(float2(p.y, p.z), freq);
        g_me = float3(0.0f, d.x, d.y);
    } else if (me == 1) {
        float2 d = sg_analytic_2d_grad(float2(p.z, p.x), freq);
        g_me = float3(d.y, 0.0f, d.x);
    } else {
        float2 d = sg_analytic_2d_grad(float2(p.x, p.y), freq);
        g_me = float3(d.x, d.y, 0.0f);
    }

    return sg_from_3d_grad(Nn, w0 * g_ma + w1 * g_me);
}

// -----------------------------------------------------------------------------
// 4. Normal Resolution with Guaranteed Anti-Inversion & Zero Black Acne
// -----------------------------------------------------------------------------
// Guarantees for all front-facing / grazing inputs (dot(N_geo, V) >= 0):
//   1. length(N) == 1 (finite, zero NaN/Inf)
//   2. dot(N, N_geo) >= 0.25  (max tilt <= 75.52 deg, never flips hemisphere)
//   3. dot(N, V)     >= 0.05  (zero grazing-angle black acne / shadow acne)

public float3 sg_resolve_normal(float3 N_geo, float3 V, float3 surf_grad, float scale) {
    float3 Ng = sg_safe_normalize(sg_sanitize_vec3(N_geo), float3(0.0f, 0.0f, 1.0f));
    float3 Vn = sg_safe_normalize(sg_sanitize_vec3(V), Ng);

    float s = (isnan(scale) || isinf(scale)) ? 0.0f : scale;
    float3 g = sg_from_3d_grad(Ng, surf_grad) * s;

    // Step 1: Enforce dot(N, Ng) >= SG_MIN_NDOTNG (0.25).
    // Since dot(g, Ng) == 0, dot(normalize(Ng - g), Ng) = 1 / sqrt(1 + |g|^2).
    // Requiring >= c_min gives |g| <= sqrt(1 - c_min^2) / c_min (~3.8648).
    float max_g = sqrt(1.0f - SG_MIN_NDOTNG_SAFE * SG_MIN_NDOTNG_SAFE) / SG_MIN_NDOTNG_SAFE;
    float g_len2 = dot(g, g);
    if (g_len2 > max_g * max_g) {
        g *= max_g * rsqrt(g_len2);
        g_len2 = max_g * max_g;
    }

    float a = dot(Ng, Vn);

    // Step 2: Handle extreme grazing where geometric normal itself has dot(Ng, Vn) < 0.05.
    if (a < SG_MIN_NDOTV_SAFE) {
        // Tilt Ng minimally toward Vn in the (Ng, Vn) plane while keeping dot(N, Ng) >= 0.25.
        float3 v_perp = Vn - a * Ng;
        float vp_len2 = dot(v_perp, v_perp);
        if (vp_len2 > SG_EPS * SG_EPS) {
            float3 u = v_perp * rsqrt(vp_len2);
            float sin_a = sqrt(max(1.0f - a * a, 0.0f));
            // Solve cos(theta)*a + sin(theta)*sin_a = v_min; clamp cos(theta) >= SG_MIN_NDOTNG_SAFE.
            // Using sin_req = clamp((v_min - a) / max(sin_a, eps), 0, max_sin).
            float max_sin = sqrt(1.0f - SG_MIN_NDOTNG_SAFE * SG_MIN_NDOTNG_SAFE);
            // Exact angle rotation toward Vn: theta = acos(a) - acos(v_min).
            float theta = max(acos(clamp(a, -1.0f, 1.0f)) - acos(SG_MIN_NDOTV_SAFE), 0.0f);
            float max_theta = acos(SG_MIN_NDOTNG_SAFE);
            float t_clamped = min(theta, max_theta);
            return sg_safe_normalize(cos(t_clamped) * Ng + sin(t_clamped) * u, Ng);
        }
        return Ng;
    }

    // Step 3: Resolve N = normalize(Ng - g).
    float3 N = sg_safe_normalize(Ng - g, Ng);
    float ndotv = dot(N, Vn);

    // Step 4: If bump tilted N past the grazing guard (dot(N, Vn) < 0.05),
    // analytically attenuate g -> t*g (t in [0, 1]) so dot(N(t), Vn) == SG_MIN_NDOTV_SAFE.
    // Because t <= 1, |t*g| <= |g| <= max_g, so dot(N(t), Ng) >= 0.25 is preserved.
    if (ndotv < SG_MIN_NDOTV_SAFE) {
        float b = dot(g, Vn);
        if (b > SG_EPS) {
            float c = SG_MIN_NDOTV_SAFE;
            float a2_c2 = max(a * a - c * c, 0.0f);
            float disc = max(b * b + g_len2 * a2_c2, 0.0f);
            float denom = a * b + c * sqrt(disc);
            float t = denom > SG_EPS ? saturate(a2_c2 / denom) : 0.0f;
            N = sg_safe_normalize(Ng - t * g, Ng);
        } else {
            N = Ng;
        }
    }

    return N;
}

// -----------------------------------------------------------------------------
// 5. Transform Helpers: Mirrored & Non-Uniformly Scaled Objects
// -----------------------------------------------------------------------------

// Transform geometric normal from object space to world space via M^-T.
// Outward orientation is preserved even when det(M) < 0 (mirrored objects).
public float3 sg_transform_normal_to_world(SGTransform xf, float3 N_obj) {
    float3 Nw = mul(xf.inv_transpose, N_obj);
    return sg_safe_normalize(Nw, float3(0.0f, 0.0f, 1.0f));
}

// Transform an object-space surface gradient to world space under arbitrary
// affine M (including non-uniform scale and reflection).
// Derivation: for displaced surface p' = p + h*N_o, world-space displacement
// along N_w scales by 1 / ||M^-T N_o||, while grad h transforms by M^-T.
public float3 sg_transform_grad_to_world(SGTransform xf, float3 N_obj, float3 sg_obj) {
    float3 N_o = sg_safe_normalize(N_obj, float3(0.0f, 0.0f, 1.0f));
    float3 Nw_unnorm = mul(xf.inv_transpose, N_o);
    float nw_len = max(length(Nw_unnorm), SG_EPS);
    float3 Nw = Nw_unnorm / nw_len;

    float3 g_o = sg_from_3d_grad(N_o, sg_obj);
    float3 g_w = mul(xf.inv_transpose, g_o) / nw_len;
    return sg_from_3d_grad(Nw, g_w);
}

// -----------------------------------------------------------------------------
// 6. Specular Anti-Aliasing (Toksvig 2005 + Kaplanyan/Tokuyoshi 2019)
// -----------------------------------------------------------------------------

// Toksvig (2005) variance-to-roughness filter from averaged normal length L in (0, 1].
// GGX/Beckmann equivalence: alpha_aa^2 = clamp(alpha^2 + 2*(1 - L)/L, alpha^2, 1.0).
public float sg_toksvig_roughness(float base_roughness, float avg_normal_len) {
    float r = clamp(base_roughness, 0.02f, 1.0f);
    float L = clamp(avg_normal_len, 1e-4f, 1.0f);
    float a = r * r;
    float toksvig_var = (1.0f - L) / L;
    float a2_aa = clamp(a * a + 2.0f * toksvig_var, a * a, 1.0f);
    return clamp(sqrt(sqrt(a2_aa)), r, 1.0f);
}

// Kaplanyan / Tokuyoshi (2019) screen-space normal-derivative Specular AA.
public float sg_kaplanyan_specular_aa(float base_roughness, float3 dNdx, float3 dNdy,
                                      float variance_scale, float threshold) {
    float r = clamp(base_roughness, 0.02f, 1.0f);
    float a = r * r;
    float v = max(variance_scale, 0.0f) * (dot(dNdx, dNdx) + dot(dNdy, dNdy));
    float kernel_r2 = min(2.0f * v, clamp(threshold, 0.0f, 1.0f));
    float a2_aa = clamp(a * a + kernel_r2, a * a, 1.0f);
    return clamp(sqrt(sqrt(a2_aa)), r, 1.0f);
}

// Analytic surface-gradient variance Specular AA (compute/raytracing friendly,
// no screen-space ddx/ddy required).
public float sg_analytic_specular_aa(float base_roughness, float3 surf_grad,
                                     float filter_width, float freq, float strength) {
    float r = clamp(base_roughness, 0.02f, 1.0f);
    float a = r * r;
    // Nyquist aliasing ratio: 0 when well-resolved, approaches 1 when sub-pixel.
    float nyquist = smoothstep(0.25f, 1.5f, max(filter_width, 0.0f) * max(freq, 0.0f));
    float grad_var = dot(surf_grad, surf_grad) * nyquist * max(strength, 0.0f);
    float a2_aa = clamp(a * a + min(grad_var, 0.5f), a * a, 1.0f);
    return clamp(sqrt(sqrt(a2_aa)), r, 1.0f);
}

// -----------------------------------------------------------------------------
// 7. Object-Space vs World-Space Evaluation Helper
// -----------------------------------------------------------------------------

public SGResolveResult sg_eval_space(SGTransform xf,
                                     float3 p_obj,
                                     float3 N_obj,
                                     float3 V_world,
                                     float freq,
                                     float bump_scale,
                                     float sharpness,
                                     float base_roughness,
                                     float filter_width,
                                     bool use_world_space) {
    SGResolveResult out_res;
    float3 N_world = sg_transform_normal_to_world(xf, N_obj);

    if (use_world_space) {
        float3 p_world = mul(xf.model_to_world, p_obj) + xf.world_origin;
        out_res.surf_grad_world = sg_from_triplanar(p_world, N_world, freq, sharpness);
    } else {
        float3 sg_obj = sg_from_triplanar(p_obj, N_obj, freq, sharpness);
        out_res.surf_grad_world = sg_transform_grad_to_world(xf, N_obj, sg_obj);
    }

    out_res.normal_world = sg_resolve_normal(N_world, V_world, out_res.surf_grad_world, bump_scale);
    out_res.roughness_aa = sg_analytic_specular_aa(
        base_roughness, out_res.surf_grad_world * bump_scale, filter_width, freq, 0.25f);
    return out_res;
}

// -----------------------------------------------------------------------------
// 8. Verification Compute Entry Point (exercises all exported APIs for slangc)
// -----------------------------------------------------------------------------

public struct SGVerifyInput {
    public float4 p_obj_freq;         // xyz = p_obj, w = freq
    public float4 n_obj_scale;        // xyz = N_obj, w = bump_scale
    public float4 v_world_rough;      // xyz = V_world, w = base_roughness
    public float4 m_row0;             // xyz = M row 0, w = sharpness
    public float4 m_row1;             // xyz = M row 1, w = filter_width
    public float4 m_row2;             // xyz = M row 2, w = use_world_space (>0.5)
    public float4 extra_grad_w;       // xyz = secondary 3D grad, w = secondary weight
};

public struct SGVerifyOutput {
    public float4 normal_rough;       // xyz = resolved N_world, w = roughness_aa
    public float4 sg_toksvig;         // xyz = composed surf_grad_world, w = toksvig_rough
    public float4 biplanar_kaplanyan; // xyz = biplanar sg, w = kaplanyan_rough
};

StructuredBuffer<SGVerifyInput>  g_sg_in;
RWStructuredBuffer<SGVerifyOutput> g_sg_out;

[shader("compute")]
[numthreads(1, 1, 1)]
public void sg_verify_kernel(uint3 tid : SV_DispatchThreadID) {
    SGVerifyInput inp = g_sg_in[tid.x];
    float3x3 M = float3x3(inp.m_row0.xyz, inp.m_row1.xyz, inp.m_row2.xyz);
    SGTransform xf = sg_make_transform(M, float3(0.0f, 0.0f, 0.0f));

    bool use_world = inp.m_row2.w > 0.5f;
    SGResolveResult r = sg_eval_space(
        xf,
        inp.p_obj_freq.xyz,
        inp.n_obj_scale.xyz,
        inp.v_world_rough.xyz,
        inp.p_obj_freq.w,
        inp.n_obj_scale.w,
        inp.m_row0.w,
        inp.v_world_rough.w,
        inp.m_row1.w,
        use_world
    );

    float3 Nw = sg_transform_normal_to_world(xf, inp.n_obj_scale.xyz);
    float3 sg_extra = sg_from_3d_grad(Nw, inp.extra_grad_w.xyz);
    float3 sg_total = sg_combine2(r.surf_grad_world, 1.0f, sg_extra, inp.extra_grad_w.w);
    float3 N_final = sg_resolve_normal(Nw, inp.v_world_rough.xyz, sg_total, inp.n_obj_scale.w);

    float3 sg_bi = sg_from_biplanar(inp.p_obj_freq.xyz, Nw, inp.p_obj_freq.w, inp.m_row0.w);
    float avg_len = 1.0f / sqrt(1.0f + dot(sg_total, sg_total));
    float r_tok = sg_toksvig_roughness(inp.v_world_rough.w, avg_len);
    float r_kap = sg_kaplanyan_specular_aa(inp.v_world_rough.w, sg_total * 0.1f, sg_bi * 0.1f, 0.25f, 0.18f);

    SGVerifyOutput o;
    o.normal_rough = float4(N_final, r.roughness_aa);
    o.sg_toksvig = float4(sg_total, r_tok);
    o.biplanar_kaplanyan = float4(sg_bi, r_kap);
    g_sg_out[tid.x] = o;
}
