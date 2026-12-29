// Bob Physical BRDF & Multi-Bounce/Contact AO (Pilares 3 & 4 — matches src/render.rt).
// Implements:
//   1. Energy-Preserving Oren-Nayar (EON, Portsmouth et al. 2025) rough diffuse (roughness > 0.4)
//   2. Multi-Scattering Specular Compensation (Turquin 2019 / Filament analytical, 0 LUT)
//   3. Multi-Bounce Colored AO (Jimenez SIGGRAPH 2016)
//   4. Short-range Contact AO helpers (3 stratified hemisphere rays, 0.02m-0.35m)
module brdf_phys;

import shared;

public static const float EON_C1 = 0.2877934095f; // 0.5 - 2 / (3 * PI)
public static const float EON_C2 = 0.0724964366f; // 2/3 - 28 / (15 * PI)
public static const float CONTACT_AO_RMIN = 0.02f;
public static const float CONTACT_AO_RMAX = 0.35f;
public static const float CONTACT_AO_STRENGTH = 0.84f;
public static const uint CONTACT_AO_RAYS = 4u;

// Directional albedo of Fujii Oren-Nayar single-scatter lobe (exact at mu=0, mu=1, and hemispherical avg).
public float eon_directional_albedo(float mu, float r, float af) {
    float c = saturate(mu);
    float g = EON_C1 * (1.0f - c) * (1.0f - 0.48857f * c);
    return clamp(af * (1.0f + r * g), af, 1.0f);
}

// Energy-Preserving Oren-Nayar (EON) diffuse BRDF (returns f_d, already divided by PI, without * nl).
// Smoothly activates above roughness > 0.4; preserves exact Lambert (albedo / PI) for smooth surfaces.
public float3 eval_eon_diffuse(float3 albedo, float roughness, float3 n, float3 wo, float3 wi) {
    if (roughness <= 0.4f) return albedo / PI;
    float r = saturate(roughness) * saturate((roughness - 0.4f) / 0.15f);
    if (r <= 1e-4f) return albedo / PI;

    float nl = saturate(dot(n, wi));
    float nv = saturate(dot(n, wo));
    float af = 1.0f / (1.0f + EON_C1 * r);

    // Single-scatter Fujii Oren-Nayar with grazing retro-reflection
    float s = dot(wi, wo) - nl * nv;
    float t = s > 0.0f ? (1.0f / max(max(nl, nv), 1e-6f)) : 1.0f;
    float3 f_ss = (albedo / PI) * (af * (1.0f + r * s * t));

    // Multi-scatter energy preservation (Kulla-Conty / EON)
    float e_wi = eon_directional_albedo(nl, r, af);
    float e_wo = eon_directional_albedo(nv, r, af);
    float e_avg = af * (1.0f + EON_C2 * r);
    float3 rho = clamp(albedo, float3(0.0f), float3(0.999f));
    float3 rho_ms = (rho * rho) * e_avg / max(float3(1.0f) - rho * (1.0f - e_avg), float3(1e-4f));
    float3 f_ms = (rho_ms / PI) * ((1.0f - e_wi) * (1.0f - e_wo) / max(1.0f - e_avg, 1e-4f));

    return max(f_ss + f_ms, float3(0.0f));
}

// Analytical GGX directional albedo E(nv, rough) (Turquin 2019 polynomial fit, 0 LUT).
public float ggx_directional_albedo(float nv, float rough) {
    float r = saturate(rough);
    float c = saturate(nv);
    float3 q = float3(2.297f, -4.639f, 2.77f)
             + c * (float3(-5.805f, 16.53f, -10.374f) + c * float3(2.597f, -8.45f, 5.775f));
    return clamp(1.0f - r * r * (q.x + r * (q.y + r * q.z)), 0.25f, 1.0f);
}

// Multi-scattering specular energy compensation for both metals and rough dielectrics (0.70-0.96).
public float3 ggx_multiscatter_comp(float3 f0, float nv, float rough) {
    float e = ggx_directional_albedo(nv, rough);
    return float3(1.0f) + f0 * (1.0f / e - 1.0f);
}

// Multi-Bounce Colored AO (Jimenez SIGGRAPH 2016): crevices inherit warm albedo saturation.
public float3 ao_multibounce_jimenez(float ao, float3 albedo) {
    float o = saturate(ao);
    if (o >= 0.999f) return float3(1.0f);
    float3 alb = saturate(albedo);
    float3 a = 2.0404f * alb - 0.3324f;
    float3 b = -4.7951f * alb + 0.6417f;
    float3 c = 2.7552f * alb + 0.6903f;
    return clamp(max(float3(o), ((o * a + b) * o + c) * o), float3(0.0f), float3(1.0f));
}

// Stratified low-to-mid hemisphere ray direction for short-range Contact AO (4 rays, 0.02m-0.35m).
public float3 contact_ao_ray_dir(float3 n, uint idx, float phi0) {
    float3 t, b;
    onb(n, t, b);
    float phi = phi0 + float(idx) * (0.5f * PI);
    float cos_t = 0.08f + 0.09f * float(idx);
    float sin_t = sqrt(max(1.0f - cos_t * cos_t, 0.0f));
    return unit(t * (sin_t * cos(phi)) + b * (sin_t * sin(phi)) + n * cos_t);
}

// Smooth quadratic falloff for short-range contact hits in [r_min, r_max].
public float contact_ao_falloff(float hit_t, float r_min, float r_max) {
    float u = saturate((hit_t - r_min) / max(r_max - r_min, 1e-4f));
    float w = 1.0f - u;
    return w * w;
}

// Resolve accumulated contact occlusion into scalar AO factor in [1 - strength, 1].
// A 90-deg rock-on-ground dihedral blocks 50% of the hemisphere, so scale by 2.0 before clamping.
public float contact_ao_resolve(float occ_sum, uint n_rays, float strength) {
    float occ = saturate((occ_sum / float(max(n_rays, 1u))) * 2.0f);
    return saturate(1.0f - occ * strength);
}

// Clamp perturbed shading normal into visible hemisphere (eliminates grazing black acne / shadow terminator).
// Guarantees dot(N_out, N_geo) >= 0.25 and (when dot(N_geo, wo) > 0) dot(N_out, wo) >= 0.05.
public float3 clamp_shading_normal(float3 n, float3 ng, float3 wo) {
    float3 res = n;
    float dng = dot(res, ng);
    if (dng < 0.25f) {
        res = unit(res + ng * (0.28f - dng));
    }
    float vng = dot(wo, ng);
    if (vng > 0.0f) {
        float nv = dot(res, wo);
        if (nv < 0.05f) {
            float t = saturate((0.06f - nv) / max(vng - nv, 1e-4f));
            res = unit(lerp(res, ng, t));
            if (dot(res, wo) < 0.05f) {
                res = unit(res + wo * (0.06f - dot(res, wo)));
            }
        }
    }
    return res;
}
