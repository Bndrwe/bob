// Bob Procedural Biome Generation — Onda 3C Natural Props Procedural 3D Meshes (0 files on disk)
// Generates PROP_FALLEN_LOG (arch 6) and PROP_BOULDER (arch 7) x 3 LODs at startup.
// Organic curved/splintered fallen logs with branch stubs + asymmetric cleaved geological boulders.
// License: MIT / Apache-2.0.
#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <simd/simd.h>
#include <vector>

namespace propgen {

// Accumulates area-weighted triangle normals for crisp geological facets & organic surfaces
static inline void recompute_vertex_normals(std::vector<PropVertex>& vs, const std::vector<uint32_t>& idx,
                                            uint32_t v_start, uint32_t i_start) {
    uint32_t v_end = (uint32_t)vs.size();
    std::vector<simd::float3> acc(v_end - v_start, simd::make_float3(0.0f, 0.0f, 0.0f));
    for (uint32_t i = i_start; i + 2 < (uint32_t)idx.size(); i += 3) {
        uint32_t ia = idx[i], ib = idx[i + 1], ic = idx[i + 2];
        if (ia < v_start || ib < v_start || ic < v_start) continue;
        simd::float3 pa = vs[ia].pos_wind.xyz, pb = vs[ib].pos_wind.xyz, pc = vs[ic].pos_wind.xyz;
        simd::float3 fn = simd::cross(pb - pa, pc - pa);
        acc[ia - v_start] += fn;
        acc[ib - v_start] += fn;
        acc[ic - v_start] += fn;
    }
    for (uint32_t v = v_start; v < v_end; ++v) {
        simd::float3 n = acc[v - v_start];
        float l = simd::length(n);
        if (l > 1e-6f) {
            n /= l;
            vs[v].norm_ao.x = n.x; vs[v].norm_ao.y = n.y; vs[v].norm_ao.z = n.z;
        }
    }
}

// 6. Fallen Mossy Forest Log & Thick Branch (PROP_FALLEN_LOG, 0.9-2.4m len, 0.14-0.30m diam)
// Organic curved spine, fluted bark cross-section, broken/splintered ends, and side branch stub.
static void build_fallen_log(uint32_t lod, std::vector<PropVertex>& vs, std::vector<uint32_t>& idx) {
    uint32_t rng = 0x7A4F2101u + lod * 107u;
    const uint32_t rings = (lod == 0) ? 14u : ((lod == 1) ? 9u : 6u);
    const uint32_t sides = (lod == 0) ? 14u : ((lod == 1) ? 10u : 7u);
    const float len = 1.65f;       // scaled 0.58..1.42 -> 0.95..2.35 m
    const float base_r = 0.105f;   // scaled 0.58..1.42 -> 0.12..0.30 m diameter

    auto spine_pt = [&](float t) -> simd::float3 {
        float x = (t - 0.5f) * len;
        float z = std::sin(t * kPi) * 0.11f + std::sin(t * kTau) * 0.032f;
        // Slight ground-hugging arch with grounded ends (y=0 sits on soil surface, bottom sinks ~3.5cm)
        float y = base_r * 0.78f + std::sin(t * kPi) * 0.022f - 0.018f * std::pow(t - 0.5f, 2.0f);
        return simd::make_float3(x, y, z);
    };

    auto log_radius = [&](float t, float ang) -> float {
        float taper = 1.14f - 0.34f * t;
        // Knot bulge near t = 0.38
        float knot = 0.16f * std::exp(-std::pow((t - 0.38f) * 9.0f, 2.0f)) * std::max(0.0f, std::sin(ang - 0.4f));
        // Fluted organic bark lobes (never a smooth cylinder)
        float flute = 1.0f + 0.085f * std::sin(ang * 3.0f + t * 4.2f)
                           + 0.055f * std::cos(ang * 5.0f - t * 6.8f)
                           + 0.035f * std::sin(ang * 7.0f + t * 3.1f);
        return base_r * taper * (flute + knot);
    };

    uint32_t v_start = (uint32_t)vs.size();
    uint32_t i_start = (uint32_t)idx.size();
    std::vector<simd::float3> ring_c(rings + 1), ring_t(rings + 1), ring_u(rings + 1), ring_v(rings + 1);

    for (uint32_t r = 0; r <= rings; ++r) {
        float t = (float)r / (float)rings;
        simd::float3 c = spine_pt(t);
        simd::float3 tang = simd::normalize(spine_pt(std::min(t + 0.03f, 1.0f)) - spine_pt(std::max(t - 0.03f, 0.0f)));
        simd::float3 u_ax = simd::normalize(simd::cross(simd::make_float3(0.0f, 1.0f, 0.0f), tang));
        simd::float3 v_ax = simd::cross(tang, u_ax);
        ring_c[r] = c; ring_t[r] = tang; ring_u[r] = u_ax; ring_v[r] = v_ax;

        for (uint32_t s = 0; s < sides; ++s) {
            float ang = kTau * (float)s / (float)sides;
            float rad = log_radius(t, ang);
            // Jagged splintered axial offset at both ends (r == 0 or r == rings)
            float end_jag = 0.0f;
            if (r == 0) {
                end_jag = -(0.025f + 0.052f * std::pow(0.5f + 0.5f * std::sin(ang * 3.0f + 0.7f), 2.0f)
                                   + 0.028f * std::sin(ang * 7.0f + 1.3f));
            } else if (r == rings) {
                end_jag = +(0.030f + 0.058f * std::pow(0.5f + 0.5f * std::cos(ang * 2.0f - 0.5f), 2.0f)
                                   + 0.032f * std::sin(ang * 5.0f + 2.1f));
            }
            simd::float3 dir = u_ax * std::cos(ang) + v_ax * std::sin(ang);
            simd::float3 pos = c + dir * rad + tang * end_jag;
            float h_norm = std::clamp((pos.y + 0.02f) / (base_r * 2.0f), 0.0f, 1.0f);
            float ao = 0.24f + 0.76f * std::pow(h_norm, 0.75f);
            add_v(vs, pos, 0.0f, dir, ao, 0.0f, (float)s / (float)sides, t, 0.0f);
        }
    }
    for (uint32_t r = 0; r < rings; ++r) {
        for (uint32_t s = 0; s < sides; ++s) {
            uint32_t sn = (s + 1) % sides;
            uint32_t a = v_start + r * sides + s, b = v_start + r * sides + sn;
            uint32_t c = v_start + (r + 1) * sides + sn, d = v_start + (r + 1) * sides + s;
            add_quad(idx, a, b, c, d);
        }
    }
    recompute_vertex_normals(vs, idx, v_start, i_start);

    // Jagged concave broken heartwood caps at both ends (part = 2.0 = exposed splintered wood)
    for (int end_id = 0; end_id < 2; ++end_id) {
        uint32_t r_idx = (end_id == 0) ? 0u : rings;
        float sgn = (end_id == 0) ? -1.0f : 1.0f;
        simd::float3 ctr = ring_c[r_idx] - ring_t[r_idx] * (sgn * 0.015f);
        simd::float3 cn  = ring_t[r_idx] * sgn;
        uint32_t c_vid = add_v(vs, ctr, 0.0f, cn, 0.44f, 2.0f, 0.5f, (float)end_id, 0.0f);
        uint32_t rim_start = (uint32_t)vs.size();
        for (uint32_t s = 0; s < sides; ++s) {
            PropVertex rv = vs[v_start + r_idx * sides + s];
            simd::float3 p = rv.pos_wind.xyz + (ctr - rv.pos_wind.xyz) * 0.02f;
            add_v(vs, p, 0.0f, simd::normalize(cn + rv.norm_ao.xyz * 0.25f), rv.norm_ao.w * 0.88f,
                  2.0f, (float)s / (float)sides, (float)end_id, 0.0f);
        }
        for (uint32_t s = 0; s < sides; ++s) {
            uint32_t sn = (s + 1) % sides;
            if (end_id == 0) add_tri(idx, c_vid, rim_start + sn, rim_start + s);
            else             add_tri(idx, c_vid, rim_start + s, rim_start + sn);
        }
    }

    // Broken side branch stub at knot (LOD 0 and LOD 1)
    if (lod < 2) {
        simd::float3 j = spine_pt(0.38f) + simd::make_float3(0.0f, base_r * 0.30f, 0.03f);
        simd::float3 bdir = simd::normalize(simd::make_float3(0.45f, 0.58f, 0.68f));
        float blen = 0.28f;
        std::vector<simd::float3> bpts = {
            j - bdir * 0.03f,
            j + bdir * (blen * 0.45f) + simd::make_float3(0.01f, 0.015f, -0.01f),
            j + bdir * blen + simd::make_float3(0.02f, -0.01f, 0.02f)
        };
        add_tube(vs, idx, bpts, {base_r * 0.46f, base_r * 0.33f, base_r * 0.20f}, (lod == 0) ? 7u : 5u, 0.0f, 0.0f, 0.52f, 0.0f);
        // Jagged splinter tip cap on branch stub
        uint32_t tip_c = add_v(vs, bpts.back() + bdir * 0.03f, 0.0f, bdir, 0.85f, 2.0f, 0.5f, 0.5f, 0.0f);
        uint32_t b_sides = (lod == 0) ? 7u : 5u;
        uint32_t b_rim = tip_c - b_sides;
        for (uint32_t s = 0; s < b_sides; ++s) {
            add_tri(idx, tip_c, b_rim + s, b_rim + (s + 1) % b_sides);
        }
    }
    (void)rng;
}

// 7. Geological Cleaved Forest Boulder (PROP_BOULDER, 0.25-0.75m, 3 LODs)
// Asymmetric rock cleavage planes + beveled/eroded edges + grounded base (never sphere/cube).
static void build_boulder(uint32_t lod, std::vector<PropVertex>& vs, std::vector<uint32_t>& idx) {
    uint32_t rng = 0x8E3B5901u + lod * 137u;
    const uint32_t rings = (lod == 0) ? 10u : ((lod == 1) ? 7u : 5u);
    const uint32_t segs  = (lod == 0) ? 16u : ((lod == 1) ? 11u : 8u);

    // Low-slung geological boulder nested naturally into forest bank (~0.56m wide x 0.26m tall x 0.44m deep)
    const simd::float3 ext = simd::make_float3(0.31f, 0.165f, 0.24f);

    // 7 asymmetric geological cleavage planes (normal + cut distance)
    struct Plane { simd::float3 n; float d; };
    const Plane planes[7] = {
        { simd::normalize(simd::make_float3( 0.72f,  0.54f,  0.43f)), 0.72f },
        { simd::normalize(simd::make_float3(-0.68f,  0.60f, -0.42f)), 0.70f },
        { simd::normalize(simd::make_float3( 0.18f,  0.86f, -0.48f)), 0.76f },
        { simd::normalize(simd::make_float3(-0.42f,  0.34f,  0.84f)), 0.74f },
        { simd::normalize(simd::make_float3( 0.62f, -0.18f, -0.76f)), 0.75f },
        { simd::normalize(simd::make_float3(-0.82f, -0.12f,  0.56f)), 0.78f },
        { simd::normalize(simd::make_float3( 0.08f,  0.96f,  0.26f)), 0.80f },
    };

    auto deform = [&](simd::float3 d) -> simd::float3 {
        // Soft-min intersection against cleavage planes (crisp facets with natural eroded edge bevels)
        float r = 1.08f;
        for (int p = 0; p < 7; ++p) {
            float proj = simd::dot(d, planes[p].n);
            if (proj > 0.15f) {
                float r_cut = planes[p].d / proj;
                // Smooth minimum (k = 0.095) gives natural weathered/eroded rock edges without sharp pinches
                float k = 0.095f;
                float h = std::clamp(0.5f + 0.5f * (r_cut - r) / k, 0.0f, 1.0f);
                r = r_cut * (1.0f - h) + r * h - k * h * (1.0f - h);
            }
        }
        // Subtle geological stratification & spall irregularities
        float strata = 1.0f + 0.055f * std::sin(d.y * 8.5f + d.x * 2.4f)
                            + 0.038f * std::cos(d.x * 6.2f - d.z * 5.7f);
        r *= strata;

        simd::float3 pos = simd::make_float3(d.x * ext.x, d.y * ext.y + 0.095f, d.z * ext.z) * r;
        // Solid grounded base embedded in soil (-0.055m) with slight outward flare so it never indents or floats
        if (d.y < -0.20f) { pos.x *= 1.08f; pos.z *= 1.08f; }
        if (pos.y < -0.055f) pos.y = -0.055f + (pos.y + 0.055f) * 0.12f;
        return pos;
    };

    uint32_t v_start = (uint32_t)vs.size();
    uint32_t i_start = (uint32_t)idx.size();
    for (uint32_t r = 0; r <= rings; ++r) {
        float phi = kPi * (float)r / (float)rings;
        float sp = std::sin(phi), cp = std::cos(phi);
        for (uint32_t s = 0; s < segs; ++s) {
            float th = kTau * (float)s / (float)segs;
            simd::float3 d = simd::make_float3(sp * std::cos(th), cp, sp * std::sin(th));
            simd::float3 pos = deform(d);
            float y_norm = std::clamp((pos.y + 0.045f) / (ext.y * 1.65f), 0.0f, 1.0f);
            float ao = 0.28f + 0.72f * std::pow(y_norm, 0.70f);
            add_v(vs, pos, 0.0f, d, ao, 3.0f, (float)s / (float)segs, y_norm, 0.0f);
        }
    }
    for (uint32_t r = 0; r < rings; ++r) {
        for (uint32_t s = 0; s < segs; ++s) {
            uint32_t sn = (s + 1) % segs;
            uint32_t a = v_start + r * segs + s, b = v_start + r * segs + sn;
            uint32_t c = v_start + (r + 1) * segs + sn, d = v_start + (r + 1) * segs + s;
            add_quad(idx, a, b, c, d);
        }
    }
    recompute_vertex_normals(vs, idx, v_start, i_start);

    // Secondary companion rock wedged at the base (LOD 0/1) for geological realism
    if (lod < 2) {
        uint32_t v2_start = (uint32_t)vs.size(), i2_start = (uint32_t)idx.size();
        uint32_t r2 = 4u, s2 = 7u;
        simd::float3 ctr2 = simd::make_float3(0.24f, 0.045f, -0.14f);
        simd::float3 ext2 = simd::make_float3(0.11f, 0.075f, 0.095f);
        for (uint32_t r = 0; r <= r2; ++r) {
            float phi = kPi * (float)r / (float)r2;
            for (uint32_t s = 0; s < s2; ++s) {
                float th = kTau * (float)s / (float)s2;
                simd::float3 d = simd::make_float3(std::sin(phi) * std::cos(th), std::cos(phi), std::sin(phi) * std::sin(th));
                float cut = 1.0f - 0.22f * std::max(0.0f, simd::dot(d, simd::normalize(simd::make_float3(-0.6f, 0.7f, 0.4f))));
                simd::float3 p = ctr2 + simd::make_float3(d.x * ext2.x, d.y * ext2.y, d.z * ext2.z) * cut;
                if (p.y < -0.035f) p.y = -0.035f;
                float yn = std::clamp((p.y + 0.035f) / 0.14f, 0.0f, 1.0f);
                add_v(vs, p, 0.0f, d, 0.30f + 0.65f * yn, 3.0f, (float)s / (float)s2, yn, 0.0f);
            }
        }
        for (uint32_t r = 0; r < r2; ++r) {
            for (uint32_t s = 0; s < s2; ++s) {
                uint32_t sn = (s + 1) % s2;
                add_quad(idx, v2_start + r * s2 + s, v2_start + r * s2 + sn,
                         v2_start + (r + 1) * s2 + sn, v2_start + (r + 1) * s2 + s);
            }
        }
        recompute_vertex_normals(vs, idx, v2_start, i2_start);
    }
    (void)rng;
}

} // namespace propgen
