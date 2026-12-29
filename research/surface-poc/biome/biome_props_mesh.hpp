// Bob Procedural Biome Generation — Layer 3 Startup Procedural 3D Prop Meshes (0 files on disk)
// Generates 6 botanical/mineral archetypes x 3 LODs into unified vertex/index buffers once at startup.
// Archetypes: 0=Fern, 1=Clover, 2=Mushroom, 3=Wildflower, 4=Twig, 5=Pebble. MIT/Apache-2.0.
#pragma once

#include <cmath>
#include <cstdint>
#include <simd/simd.h>
#include <vector>

static constexpr uint32_t kNumPropArchetypes = 6u;
static constexpr uint32_t kNumPropLods       = 3u;
static constexpr uint32_t kNumPropBuckets    = kNumPropArchetypes * kNumPropLods;

struct PropVertex {
    simd::float4 pos_wind;   // xyz = local pos (m), w = wind_weight [0..1]
    simd::float4 norm_ao;    // xyz = local normal,  w = self AO [0..1]
    simd::float4 part_uv;    // x = part_id, y = u, z = v, w = sss_mask
};

struct PropMeshRange {
    uint32_t indexCount;
    uint32_t indexStart;
    int32_t  baseVertex;
    uint32_t archetype;
};

struct DrawIndexedIndirectArgs {
    uint32_t indexCount;
    uint32_t instanceCount;
    uint32_t indexStart;
    int32_t  baseVertex;
    uint32_t baseInstance;
};

struct PropMeshLibrary {
    std::vector<PropVertex>    vertices;
    std::vector<uint32_t>      indices;
    PropMeshRange              ranges[kNumPropBuckets];
};

namespace propgen {

static constexpr float kPi  = 3.14159265358979323846f;
static constexpr float kTau = 6.28318530717958647692f;

static inline uint32_t pcg(uint32_t v) {
    uint32_t s = v * 747796405u + 2891336453u;
    uint32_t w = ((s >> ((s >> 28u) + 4u)) ^ s) * 277803737u;
    return (w >> 22u) ^ w;
}

static inline float h01(uint32_t& state) {
    state = pcg(state);
    return (float)(state & 0x00FFFFFFu) * (1.0f / 16777216.0f);
}

static inline uint32_t add_v(std::vector<PropVertex>& vs, simd::float3 p, float wind,
                             simd::float3 n, float ao, float part, float u, float v, float sss) {
    float l = simd::length(n);
    simd::float3 nn = (l > 1e-6f) ? (n / l) : simd::make_float3(0.0f, 1.0f, 0.0f);
    uint32_t id = (uint32_t)vs.size();
    vs.push_back({simd::make_float4(p.x, p.y, p.z, wind),
                  simd::make_float4(nn.x, nn.y, nn.z, ao),
                  simd::make_float4(part, u, v, sss)});
    return id;
}

static inline void add_tri(std::vector<uint32_t>& idx, uint32_t a, uint32_t b, uint32_t c) {
    idx.push_back(a); idx.push_back(b); idx.push_back(c);
}

static inline void add_quad(std::vector<uint32_t>& idx, uint32_t a, uint32_t b, uint32_t c, uint32_t d) {
    add_tri(idx, a, b, c); add_tri(idx, a, c, d);
}

// Helper: curved tapered stem/branch tube along 3D polyline
static void add_tube(std::vector<PropVertex>& vs, std::vector<uint32_t>& idx,
                     const std::vector<simd::float3>& pts, const std::vector<float>& rads,
                     uint32_t sides, float part, float wind_max, float ao_base, float sss) {
    uint32_t rings = (uint32_t)pts.size();
    if (rings < 2 || sides < 3) return;
    uint32_t base = (uint32_t)vs.size();
    for (uint32_t r = 0; r < rings; ++r) {
        float t = (float)r / (float)(rings - 1);
        simd::float3 tang = (r == 0) ? (pts[1] - pts[0])
                          : (r == rings - 1) ? (pts[r] - pts[r - 1])
                                             : (pts[r + 1] - pts[r - 1]);
        tang = simd::normalize(tang + simd::make_float3(1e-6f, 0.0f, 0.0f));
        simd::float3 ref = (std::fabs(tang.y) < 0.92f) ? simd::make_float3(0, 1, 0) : simd::make_float3(1, 0, 0);
        simd::float3 u_ax = simd::normalize(simd::cross(ref, tang));
        simd::float3 v_ax = simd::cross(tang, u_ax);
        float ao = ao_base + (1.0f - ao_base) * t;
        for (uint32_t s = 0; s < sides; ++s) {
            float ang = kTau * (float)s / (float)sides;
            simd::float3 n = u_ax * std::cos(ang) + v_ax * std::sin(ang);
            add_v(vs, pts[r] + n * rads[r], wind_max * t * t, n, ao, part, (float)s / (float)sides, t, sss);
        }
    }
    for (uint32_t r = 0; r < rings - 1; ++r) {
        for (uint32_t s = 0; s < sides; ++s) {
            uint32_t sn = (s + 1) % sides;
            uint32_t a = base + r * sides + s, b = base + r * sides + sn;
            uint32_t c = base + (r + 1) * sides + sn, d = base + (r + 1) * sides + s;
            add_quad(idx, a, b, c, d);
        }
    }
}

// 0. Forest Fern (PROP_FERN): Organic non-periodic arching pinnate fronds (0 alpha cards)
static void build_fern(uint32_t lod, std::vector<PropVertex>& vs, std::vector<uint32_t>& idx) {
    uint32_t rng = 0x1F3E7A01u + lod * 97u;
    const uint32_t outer_n = (lod == 0) ? 10u : ((lod == 1) ? 7u : 5u);
    const uint32_t inner_n = (lod == 0) ? 4u  : ((lod == 1) ? 3u : 0u);
    const uint32_t pairs   = (lod == 0) ? 18u : ((lod == 1) ? 11u : 7u);
    const uint32_t total_f = outer_n + inner_n;

    for (uint32_t f = 0; f < total_f; ++f) {
        bool inner = (f >= outer_n);
        uint32_t k = inner ? (f - outer_n) : f, n_ring = inner ? inner_n : outer_n;
        float yaw = (kTau * ((float)k + (inner ? 0.5f : 0.0f)) / (float)n_ring) + (h01(rng) - 0.5f) * 0.42f;
        float len = (inner ? 0.44f : 0.74f) * (0.82f + 0.34f * h01(rng));
        float arch_h = len * (inner ? 0.64f : 0.48f) * (0.85f + 0.28f * h01(rng));
        float droop = inner ? 0.44f : 0.72f, roll = (h01(rng) - 0.5f) * 0.28f;
        float sway_lat = (h01(rng) - 0.5f) * 0.14f;
        simd::float3 fwd = simd::make_float3(std::cos(yaw), 0.0f, std::sin(yaw));
        simd::float3 rgt = simd::make_float3(-fwd.z, 0.0f, fwd.x), up = simd::make_float3(0.0f, 1.0f, 0.0f);

        auto spine = [&](float t) {
            float y = -0.025f + arch_h * (1.78f * t - droop * 1.42f * t * t);
            return fwd * (len * t) + rgt * (sway_lat * len * t * t) + up * y;
        };

        uint32_t segs = (lod == 0) ? 8u : 5u, rb = (uint32_t)vs.size();
        for (uint32_t s = 0; s <= segs; ++s) {
            float t = (float)s / (float)segs; simd::float3 p = spine(t);
            float w = 0.0045f * (1.0f - t * 0.80f), ao = 0.26f + 0.64f * t;
            add_v(vs, p - rgt * w, t * t, up, ao, 0.0f, 0.0f, t, 0.22f);
            add_v(vs, p + rgt * w, t * t, up, ao, 0.0f, 1.0f, t, 0.22f);
        }
        for (uint32_t s = 0; s < segs; ++s) {
            uint32_t a = rb + s * 2; add_quad(idx, a, a + 1, a + 3, a + 2);
        }

        // Staggered organic lateral pinnae (alternating jitter breaks FFT periodicity!)
        for (uint32_t p = 0; p < pairs; ++p) {
            float t_base = 0.12f + 0.86f * ((float)p / (float)(pairs - 1));
            for (int side = -1; side <= 1; side += 2) {
                float sf = (float)side;
                float t = std::clamp(t_base + (sf > 0 ? 0.021f : -0.015f) + (h01(rng) - 0.5f) * 0.028f, 0.10f, 0.98f);
                simd::float3 c0 = spine(t);
                simd::float3 tang = simd::normalize(spine(std::min(t + 0.04f, 1.0f)) - spine(std::max(t - 0.04f, 0.0f)));
                simd::float3 fn = simd::normalize(simd::cross(rgt, tang));
                if (fn.y < 0.0f) fn = -fn;
                float env = std::sin(std::pow(t, 0.68f) * kPi);
                float pin_len = len * 0.22f * env * (0.76f + 0.44f * h01(rng));
                float pin_w   = len * 0.021f * (0.45f + 0.55f * env);
                float ao_r = 0.20f + 0.58f * t;
                float fwd_ang = 0.36f + 0.32f * t + (h01(rng) - 0.5f) * 0.24f;
                simd::float3 pdir = simd::normalize(rgt * sf + tang * fwd_ang + fn * (0.08f + sf * roll));
                simd::float3 pwid = simd::normalize(simd::cross(fn, pdir));
                simd::float3 pn = simd::normalize(fn + rgt * (sf * 0.28f) + pwid * 0.12f);
                simd::float3 m1 = c0 + pdir * (pin_len * 0.45f) + fn * (pin_w * 0.30f);
                simd::float3 tip = c0 + pdir * pin_len - up * (pin_len * (0.22f + 0.16f * h01(rng)));
                uint32_t v0 = add_v(vs, c0, t * t, pn, ao_r, 1.0f, 0.0f, t, 0.72f);
                uint32_t v1 = add_v(vs, m1 + pwid * pin_w, t * t, simd::normalize(pn + pwid * 0.38f), ao_r + 0.14f, 1.0f, 0.5f, t, 0.85f);
                uint32_t v2 = add_v(vs, m1 - pwid * pin_w, t * t, simd::normalize(pn - pwid * 0.38f), ao_r + 0.14f, 1.0f, 0.5f, t, 0.85f);
                uint32_t v3 = add_v(vs, tip, t * t, simd::normalize(pn - up * 0.18f), std::min(ao_r + 0.22f, 1.0f), 1.0f, 1.0f, t, 0.94f);
                add_tri(idx, v0, v1, v3); add_tri(idx, v0, v3, v2);
            }
        }
    }
}

// 1. Forest Clover / Groundcover Mat (PROP_CLOVER): Dense ground-hugging trifoliate cushions
static void build_clover(uint32_t lod, std::vector<PropVertex>& vs, std::vector<uint32_t>& idx) {
    uint32_t rng = 0x2C70FE01u + lod * 131u;
    const uint32_t stems = (lod == 0) ? 16u : ((lod == 1) ? 10u : 5u);
    const uint32_t lsegs = (lod == 0) ? 5u  : ((lod == 1) ? 3u : 2u);

    for (uint32_t s = 0; s < stems; ++s) {
        float rad = (s == 0) ? 0.008f : (0.025f + 0.125f * std::sqrt(h01(rng)));
        float ang = kTau * ((float)s / (float)stems) + (h01(rng) - 0.5f) * 0.85f;
        float h   = 0.024f + 0.044f * h01(rng);
        float lean_x = (h01(rng) - 0.5f) * 0.032f, lean_z = (h01(rng) - 0.5f) * 0.032f;
        simd::float3 base = simd::make_float3(std::cos(ang) * rad, -0.016f, std::sin(ang) * rad);
        simd::float3 top  = simd::make_float3(base.x + lean_x, h, base.z + lean_z);

        // Thin vertical stem (only at LOD 0/1)
        if (lod < 2) {
            simd::float3 mid = (base + top) * 0.5f + simd::make_float3(lean_x * 0.25f, 0.005f, lean_z * 0.25f);
            add_tube(vs, idx, {base, mid, top}, {0.0022f, 0.0018f, 0.0014f}, 3u, 0.0f, 0.35f, 0.32f, 0.3f);
        }

        // 3 rounded heart/oval leaflets around stem apex
        float leaf_yaw0 = h01(rng) * kTau;
        float leaf_r = (0.022f + 0.014f * h01(rng)) * ((lod == 2) ? 1.18f : 1.0f);
        float tint_v = h01(rng);
        for (uint32_t lf = 0; lf < 3u; ++lf) {
            float ly = leaf_yaw0 + (float)lf * (kTau / 3.0f) + (h01(rng) - 0.5f) * 0.20f;
            simd::float3 lfwd = simd::make_float3(std::cos(ly), 0.0f, std::sin(ly));
            simd::float3 lrgt = simd::make_float3(-lfwd.z, 0.0f, lfwd.x);
            simd::float3 lup  = simd::normalize(simd::make_float3(lean_x * 2.5f, 1.0f, lean_z * 2.5f));
            float tilt_down = 0.14f + 0.16f * h01(rng);

            uint32_t c_id = add_v(vs, top + lfwd * (leaf_r * 0.12f), 0.45f, lup, 0.62f, 1.0f, 0.0f, tint_v, 0.72f);
            uint32_t prev = 0;
            for (uint32_t k = 0; k <= lsegs; ++k) {
                float u = (float)k / (float)lsegs; // 0..1 around fan from -68deg to +68deg
                float a = (u - 0.5f) * 2.35f;
                // Subtle heart-shaped notch at tip (a ~ 0)
                float notch = 1.0f - 0.12f * std::exp(-a * a * 10.0f);
                float r_a = leaf_r * (0.72f + 0.36f * std::cos(a)) * notch;
                simd::float3 pt = top + lfwd * (r_a * std::cos(a) + leaf_r * 0.35f)
                                + lrgt * (r_a * std::sin(a)) - lup * (r_a * tilt_down);
                simd::float3 nn = simd::normalize(lup + lfwd * 0.18f + lrgt * (std::sin(a) * 0.15f));
                uint32_t vid = add_v(vs, pt, 0.52f, nn, 0.88f, 1.0f, 1.0f, tint_v, 0.82f);
                if (k > 0) add_tri(idx, c_id, prev, vid);
                prev = vid;
            }
        }
    }
}

// 2. Forest Mushroom Cluster (PROP_MUSHROOM_FLOWER part A): 4 mushrooms with convex caps + pale stems
static void build_mushroom(uint32_t lod, std::vector<PropVertex>& vs, std::vector<uint32_t>& idx) {
    uint32_t rng = 0x3A5B8C01u + lod * 73u;
    const uint32_t count = (lod == 0) ? 4u : ((lod == 1) ? 3u : 2u);
    const uint32_t segs  = (lod == 0) ? 10u : ((lod == 1) ? 7u : 5u);

    for (uint32_t m = 0; m < count; ++m) {
        float sc  = (m == 0) ? 1.0f : (0.52f + 0.34f * h01(rng));
        float off = (m == 0) ? 0.0f : (0.028f + 0.036f * h01(rng));
        float ang = (float)m * 2.18f + h01(rng) * 0.6f;
        float h   = (0.068f + 0.038f * h01(rng)) * sc;
        float cr  = (0.032f + 0.018f * h01(rng)) * sc;
        float lean = (m == 0) ? 0.010f : (0.020f * sc);
        simd::float3 dir = simd::make_float3(std::cos(ang), 0.0f, std::sin(ang));
        simd::float3 b0 = dir * off + simd::make_float3(0.0f, -0.012f, 0.0f);
        simd::float3 b1 = b0 + dir * (lean * 0.45f) + simd::make_float3(0.0f, h * 0.55f, 0.0f);
        simd::float3 b2 = b0 + dir * lean + simd::make_float3(0.0f, h, 0.0f);

        // Pale curved stem (part 0)
        add_tube(vs, idx, {b0, b1, b2}, {cr * 0.28f, cr * 0.19f, cr * 0.16f}, (lod == 0) ? 6u : 4u, 0.0f, 0.06f, 0.38f, 0.20f);

        // Convex ochre/brown cap dome (part 1) + dark underside gills (part 2)
        simd::float3 cap_c = b2 + simd::make_float3(0.0f, cr * 0.42f, 0.0f);
        uint32_t apex = add_v(vs, cap_c, 0.08f, simd::make_float3(0, 1, 0), 1.0f, 1.0f, 0.0f, 0.0f, 0.25f);
        uint32_t gill_c = add_v(vs, b2 - simd::make_float3(0.0f, cr * 0.05f, 0.0f), 0.06f, simd::make_float3(0, -1, 0), 0.28f, 2.0f, 0.0f, 1.0f, 0.10f);

        const uint32_t rings = (lod == 0) ? 3u : 2u;
        uint32_t rbase = (uint32_t)vs.size();
        for (uint32_t r = 1; r <= rings; ++r) {
            float fr = (float)r / (float)rings;
            float rr = cr * std::sin(fr * kPi * 0.52f);
            float yy = cr * 0.42f * std::cos(fr * kPi * 0.55f);
            for (uint32_t s = 0; s < segs; ++s) {
                float a = kTau * (float)s / (float)segs;
                float wob = 1.0f + 0.08f * std::sin(a * 3.0f + (float)m);
                simd::float3 dp = simd::make_float3(std::cos(a) * rr * wob, yy, std::sin(a) * rr * wob);
                simd::float3 nn = simd::normalize(simd::make_float3(std::cos(a) * fr, 1.0f - fr * 0.65f, std::sin(a) * fr));
                add_v(vs, b2 + dp, 0.08f, nn, 0.55f + 0.45f * (1.0f - fr * 0.5f), 1.0f, fr, (float)m * 0.25f, 0.30f);
            }
        }
        for (uint32_t s = 0; s < segs; ++s) {
            uint32_t sn = (s + 1) % segs;
            add_tri(idx, apex, rbase + s, rbase + sn);
        }
        for (uint32_t r = 0; r < rings - 1; ++r) {
            for (uint32_t s = 0; s < segs; ++s) {
                uint32_t sn = (s + 1) % segs;
                uint32_t a = rbase + r * segs + s, b = rbase + r * segs + sn;
                uint32_t c = rbase + (r + 1) * segs + sn, d = rbase + (r + 1) * segs + s;
                add_quad(idx, a, b, c, d);
            }
        }
        uint32_t rim = rbase + (rings - 1) * segs;
        for (uint32_t s = 0; s < segs; ++s) {
            uint32_t sn = (s + 1) % segs;
            add_tri(idx, gill_c, rim + sn, rim + s);
        }
    }
}

// 3. White Forest Wildflower (PROP_MUSHROOM_FLOWER part B): 5-petal white anemone + yellow center
static void build_wildflower(uint32_t lod, std::vector<PropVertex>& vs, std::vector<uint32_t>& idx) {
    uint32_t rng = 0x4F10BE01u + lod * 61u;
    const uint32_t blooms = (lod == 0) ? 3u : ((lod == 1) ? 2u : 1u);

    // Small basal leaf rosette (3 green leaves)
    for (uint32_t lf = 0; lf < 3u; ++lf) {
        float a = (float)lf * (kTau / 3.0f) + 0.4f;
        simd::float3 fd = simd::make_float3(std::cos(a), 0.18f, std::sin(a));
        simd::float3 rt = simd::make_float3(-fd.z, 0.0f, fd.x);
        simd::float3 n  = simd::make_float3(0, 1, 0);
        uint32_t v0 = add_v(vs, simd::make_float3(0, 0.004f, 0), 0.1f, n, 0.45f, 1.0f, 0.0f, 0.2f, 0.6f);
        uint32_t v1 = add_v(vs, fd * 0.032f + rt * 0.015f, 0.25f, n, 0.78f, 1.0f, 0.5f, 0.2f, 0.7f);
        uint32_t v2 = add_v(vs, fd * 0.032f - rt * 0.015f, 0.25f, n, 0.78f, 1.0f, 0.5f, 0.2f, 0.7f);
        uint32_t v3 = add_v(vs, fd * 0.062f - simd::make_float3(0, 0.008f, 0), 0.35f, n, 0.88f, 1.0f, 1.0f, 0.2f, 0.75f);
        add_tri(idx, v0, v1, v3); add_tri(idx, v0, v3, v2);
    }

    for (uint32_t b = 0; b < blooms; ++b) {
        float ang = (float)b * 2.2f + h01(rng) * 0.5f;
        float h = 0.085f + 0.055f * h01(rng);
        simd::float3 off = simd::make_float3(std::cos(ang), 0.0f, std::sin(ang)) * (0.018f + 0.032f * (float)b);
        simd::float3 p0 = off * 0.35f + simd::make_float3(0, -0.012f, 0);
        simd::float3 p1 = off * 0.75f + simd::make_float3(0, h * 0.55f, 0);
        simd::float3 p2 = off + simd::make_float3(0, h, 0);
        add_tube(vs, idx, {p0, p1, p2}, {0.0020f, 0.0016f, 0.0013f}, 3u, 0.0f, 0.65f, 0.40f, 0.35f);

        // Golden center button (part 3)
        float cr = 0.0055f;
        uint32_t cc = add_v(vs, p2 + simd::make_float3(0, cr * 0.6f, 0), 0.75f, simd::make_float3(0, 1, 0), 1.0f, 3.0f, 0.5f, 0.5f, 0.4f);
        uint32_t cb = (uint32_t)vs.size();
        for (uint32_t s = 0; s < 5u; ++s) {
            float a = kTau * (float)s / 5.0f;
            add_v(vs, p2 + simd::make_float3(std::cos(a) * cr, 0.001f, std::sin(a) * cr), 0.75f,
                  simd::make_float3(std::cos(a) * 0.4f, 0.9f, std::sin(a) * 0.4f), 0.92f, 3.0f, 0.5f, 0.5f, 0.4f);
        }
        for (uint32_t s = 0; s < 5u; ++s) add_tri(idx, cc, cb + s, cb + (s + 1) % 5u);

        // 5 delicate white petals (part 2)
        float pl = 0.022f + 0.006f * h01(rng), pw = pl * 0.44f;
        for (uint32_t p = 0; p < 5u; ++p) {
            float a = kTau * (float)p / 5.0f + (float)b * 0.35f;
            simd::float3 fd = simd::make_float3(std::cos(a), 0.24f, std::sin(a));
            simd::float3 rt = simd::make_float3(-std::sin(a), 0.0f, std::cos(a));
            simd::float3 n  = simd::normalize(simd::make_float3(-std::cos(a) * 0.2f, 1.0f, -std::sin(a) * 0.2f));
            uint32_t v0 = add_v(vs, p2 + fd * 0.003f, 0.76f, n, 0.78f, 2.0f, 0.0f, 0.0f, 0.85f);
            uint32_t v1 = add_v(vs, p2 + fd * (pl * 0.58f) + rt * pw, 0.80f, n, 0.96f, 2.0f, 0.6f, 0.0f, 0.95f);
            uint32_t v2 = add_v(vs, p2 + fd * (pl * 0.58f) - rt * pw, 0.80f, n, 0.96f, 2.0f, 0.6f, 0.0f, 0.95f);
            uint32_t v3 = add_v(vs, p2 + fd * pl - simd::make_float3(0, 0.003f, 0), 0.84f, n, 1.00f, 2.0f, 1.0f, 0.0f, 0.98f);
            add_tri(idx, v0, v1, v3); add_tri(idx, v0, v3, v2);
        }
    }
}

// 4. Fallen Forest Twig / Branch (PROP_TWIG_PEBBLE part A): Curved forked dark-barked stick
static void build_twig(uint32_t lod, std::vector<PropVertex>& vs, std::vector<uint32_t>& idx) {
    uint32_t rng = 0x5B7A1201u + lod * 43u;
    const uint32_t sides = (lod == 0) ? 6u : ((lod == 1) ? 5u : 4u);
    const uint32_t segs  = (lod == 0) ? 6u : 4u;
    float len = 0.34f;
    std::vector<simd::float3> pts; std::vector<float> rads;
    for (uint32_t i = 0; i <= segs; ++i) {
        float t = (float)i / (float)segs;
        float x = (t - 0.5f) * len;
        float z = std::sin(t * kPi) * 0.038f + (h01(rng) - 0.5f) * 0.012f;
        float y = 0.010f + std::sin(t * kPi) * 0.011f;
        pts.push_back(simd::make_float3(x, y, z));
        rads.push_back(0.0155f * (1.0f - 0.40f * t));
    }
    add_tube(vs, idx, pts, rads, sides, 0.0f, 0.0f, 0.58f, 0.0f);

    // Forked side shoot at LOD 0/1
    if (lod < 2) {
        simd::float3 j = pts[segs / 2];
        std::vector<simd::float3> bpts = {
            j, j + simd::make_float3(0.045f, 0.010f, 0.036f),
            j + simd::make_float3(0.095f, 0.016f, 0.072f)
        };
        add_tube(vs, idx, bpts, {0.0068f, 0.0046f, 0.0024f}, (lod == 0) ? 5u : 4u, 0.0f, 0.0f, 0.65f, 0.0f);
    }
}

// 5. Asymmetric Cleaved Forest Pebbles (PROP_TWIG_PEBBLE part B): Faceted organic stones, never smooth spheres
static void build_pebble(uint32_t lod, std::vector<PropVertex>& vs, std::vector<uint32_t>& idx) {
    uint32_t rng = 0x6D9E3401u + lod * 89u;
    const uint32_t count = (lod == 0) ? 3u : ((lod == 1) ? 2u : 1u);
    const uint32_t rings = (lod == 0) ? 4u : 3u;
    const uint32_t segs  = (lod == 0) ? 8u : ((lod == 1) ? 6u : 5u);

    for (uint32_t p = 0; p < count; ++p) {
        float sc = (p == 0) ? 1.0f : (0.50f + 0.30f * h01(rng));
        float ang = (float)p * 2.4f + 0.3f;
        simd::float3 ctr = (p == 0) ? simd::make_float3(0.0f, 0.012f, 0.0f)
                                    : simd::make_float3(std::cos(ang) * 0.068f, 0.008f * sc, std::sin(ang) * 0.068f);
        simd::float3 ext = simd::make_float3(0.044f, 0.024f, 0.034f) * sc;
        // 3 random cleavage planes to give crisp asymmetric rock facets
        simd::float3 c0 = simd::normalize(simd::make_float3(0.7f, 0.5f, 0.4f));
        simd::float3 c1 = simd::normalize(simd::make_float3(-0.6f, 0.65f, -0.35f));
        simd::float3 c2 = simd::normalize(simd::make_float3(0.2f, 0.45f, -0.82f));

        auto deform = [&](simd::float3 d) {
            float r = 1.0f;
            float d0 = simd::dot(d, c0); if (d0 > 0.58f) r *= 0.82f + (0.58f / d0) * 0.18f;
            float d1 = simd::dot(d, c1); if (d1 > 0.55f) r *= 0.80f + (0.55f / d1) * 0.20f;
            float d2 = simd::dot(d, c2); if (d2 > 0.60f) r *= 0.84f + (0.60f / d2) * 0.16f;
            r *= 0.88f + 0.20f * std::sin(d.x * 5.2f + (float)p * 1.9f) * std::cos(d.z * 4.7f);
            simd::float3 pos = ctr + simd::make_float3(d.x * ext.x, d.y * ext.y, d.z * ext.z) * r;
            if (pos.y < -0.008f) pos.y = -0.008f; // flat grounded bottom
            return pos;
        };

        uint32_t base = (uint32_t)vs.size();
        for (uint32_t r = 0; r <= rings; ++r) {
            float phi = kPi * (float)r / (float)rings;
            for (uint32_t s = 0; s < segs; ++s) {
                float th = kTau * (float)s / (float)segs;
                simd::float3 d = simd::make_float3(std::sin(phi) * std::cos(th), std::cos(phi), std::sin(phi) * std::sin(th));
                simd::float3 pos = deform(d);
                float ao = 0.42f + 0.58f * std::max(0.0f, d.y * 0.5f + 0.5f);
                add_v(vs, pos, 0.0f, d, ao, 3.0f, (float)s / (float)segs, (float)p * 0.33f, 0.0f);
            }
        }
        for (uint32_t r = 0; r < rings; ++r) {
            for (uint32_t s = 0; s < segs; ++s) {
                uint32_t sn = (s + 1) % segs;
                uint32_t a = base + r * segs + s, b = base + r * segs + sn;
                uint32_t c = base + (r + 1) * segs + sn, d = base + (r + 1) * segs + s;
                add_quad(idx, a, b, c, d);
            }
        }
    }
}

} // namespace propgen

static inline PropMeshLibrary build_procedural_prop_library() {
    PropMeshLibrary lib;
    lib.vertices.reserve(8192);
    lib.indices.reserve(16384);
    for (uint32_t arch = 0; arch < kNumPropArchetypes; ++arch) {
        for (uint32_t lod = 0; lod < kNumPropLods; ++lod) {
            uint32_t b = arch * kNumPropLods + lod;
            int32_t base_v = (int32_t)lib.vertices.size();
            uint32_t idx_start = (uint32_t)lib.indices.size();
            std::vector<PropVertex> local_v;
            std::vector<uint32_t> local_i;
            if (arch == 0) propgen::build_fern(lod, local_v, local_i);
            else if (arch == 1) propgen::build_clover(lod, local_v, local_i);
            else if (arch == 2) propgen::build_mushroom(lod, local_v, local_i);
            else if (arch == 3) propgen::build_wildflower(lod, local_v, local_i);
            else if (arch == 4) propgen::build_twig(lod, local_v, local_i);
            else propgen::build_pebble(lod, local_v, local_i);
            lib.vertices.insert(lib.vertices.end(), local_v.begin(), local_v.end());
            lib.indices.insert(lib.indices.end(), local_i.begin(), local_i.end());
            lib.ranges[b] = { (uint32_t)local_i.size(), idx_start, base_v, arch };
        }
    }
    return lib;
}
