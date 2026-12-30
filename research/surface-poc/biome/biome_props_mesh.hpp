// Bob Procedural Biome Generation — Layer 3 (Onda 3C) Procedural 3D Prop Meshes (0 files on disk)
// Generates 8 botanical/natural archetypes x 3 LODs into unified vertex/index buffers at startup.
// 0=Fern, 1=Clover, 2=Mushroom, 3=Wildflower, 4=Twig, 5=Pebble, 6=FallenLog, 7=Boulder. MIT/Apache-2.0.
#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <simd/simd.h>
#include <vector>

static constexpr uint32_t kNumPropArchetypes = 8u;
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
    std::vector<PropVertex> vertices;
    std::vector<uint32_t>   indices;
    PropMeshRange           ranges[kNumPropBuckets];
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

static void add_tube(std::vector<PropVertex>& vs, std::vector<uint32_t>& idx,
                     const std::vector<simd::float3>& pts, const std::vector<float>& rads,
                     uint32_t sides, float part, float wind_max, float ao_base, float sss) {
    uint32_t rings = (uint32_t)pts.size();
    if (rings < 2 || sides < 3) return;
    uint32_t base = (uint32_t)vs.size();
    for (uint32_t r = 0; r < rings; ++r) {
        float t = (float)r / (float)(rings - 1);
        simd::float3 tang = (r == 0) ? (pts[1] - pts[0])
                          : (r == rings - 1) ? (pts[r] - pts[r - 1]) : (pts[r + 1] - pts[r - 1]);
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
            add_quad(idx, base + r * sides + s, base + r * sides + sn,
                     base + (r + 1) * sides + sn, base + (r + 1) * sides + s);
        }
    }
}

// 0. AAA Forest Fern (PROP_FERN): True lanceolate fronds, 3D twist, clear rachis, 13% dry lower fronds
static void build_fern(uint32_t lod, std::vector<PropVertex>& vs, std::vector<uint32_t>& idx) {
    uint32_t rng = 0x1F3E7A01u + lod * 97u;
    const uint32_t outer_n = (lod == 0) ? 11u : ((lod == 1) ? 7u : 5u);
    const uint32_t inner_n = (lod == 0) ? 4u  : ((lod == 1) ? 3u : 0u);
    const uint32_t pairs   = (lod == 0) ? 19u : ((lod == 1) ? 11u : 7u);
    const uint32_t total_f = outer_n + inner_n;

    for (uint32_t f = 0; f < total_f; ++f) {
        bool inner = (f >= outer_n);
        // 13-14% of outer lower fronds are dried/yellowed near the soil (part = 2.0)
        bool is_dry = (!inner && (f == 1u || (outer_n >= 10u && f == 7u)));
        float pin_part = is_dry ? 2.0f : 1.0f;
        uint32_t k = inner ? (f - outer_n) : f, n_ring = inner ? inner_n : outer_n;
        float yaw = (kTau * ((float)k + (inner ? 0.5f : 0.0f)) / (float)n_ring) + (h01(rng) - 0.5f) * 0.40f;
        float len = (inner ? 0.46f : (is_dry ? 0.62f : 0.78f)) * (0.84f + 0.30f * h01(rng));
        float arch_h = len * (inner ? 0.66f : (is_dry ? 0.28f : 0.48f)) * (0.86f + 0.26f * h01(rng));
        float droop = inner ? 0.42f : (is_dry ? 0.92f : 0.72f);
        float twist_rate = (h01(rng) - 0.5f) * 0.58f; // 3D helical frond twist
        float sway_lat = (h01(rng) - 0.5f) * 0.14f;
        simd::float3 fwd = simd::make_float3(std::cos(yaw), 0.0f, std::sin(yaw));
        simd::float3 rgt = simd::make_float3(-fwd.z, 0.0f, fwd.x), up = simd::make_float3(0.0f, 1.0f, 0.0f);

        auto spine = [&](float t) {
            float y = -0.025f + arch_h * (1.76f * t - droop * 1.42f * t * t);
            return fwd * (len * t) + rgt * (sway_lat * len * t * t) + up * y;
        };

        // Visible olive-brown rachis (central vein stem, part = 0.0)
        uint32_t segs = (lod == 0) ? 9u : 5u, rb = (uint32_t)vs.size();
        for (uint32_t s = 0; s <= segs; ++s) {
            float t = (float)s / (float)segs; simd::float3 p = spine(t);
            float w = 0.0058f * (1.0f - t * 0.78f), ao = 0.28f + 0.66f * t;
            add_v(vs, p - rgt * w, t * t, up, ao, 0.0f, 0.0f, t, 0.22f);
            add_v(vs, p + rgt * w, t * t, up, ao, 0.0f, 1.0f, t, 0.22f);
        }
        for (uint32_t s = 0; s < segs; ++s) add_quad(idx, rb + s * 2, rb + s * 2 + 1, rb + s * 2 + 3, rb + s * 2 + 2);

        // Lanceolate pinnae: narrower at base, widest at mid-frond (t ~ 0.38), tapering sharply to apex
        for (uint32_t p = 0; p < pairs; ++p) {
            float t_base = 0.11f + 0.87f * ((float)p / (float)(pairs - 1));
            for (int side = -1; side <= 1; side += 2) {
                float sf = (float)side;
                float t = std::clamp(t_base + (sf > 0 ? 0.022f : -0.017f) + (h01(rng) - 0.5f) * 0.040f, 0.09f, 0.985f);
                simd::float3 c0 = spine(t);
                simd::float3 tang = simd::normalize(spine(std::min(t + 0.04f, 1.0f)) - spine(std::max(t - 0.04f, 0.0f)));
                simd::float3 fn = simd::normalize(simd::cross(rgt, tang));
                if (fn.y < 0.0f) fn = -fn;
                // True lanceolate envelope: small basal pinnae, widest at ~0.38, fine pointed tip
                float lance = std::pow(std::sin(std::pow(t, 0.62f) * kPi), 0.92f) * (1.12f - 0.42f * t);
                float pin_len = len * 0.235f * lance * (0.80f + 0.36f * h01(rng));
                float pin_w   = len * 0.024f * (0.38f + 0.62f * lance);
                float ao_r = 0.22f + 0.58f * t;
                float tw = twist_rate * (t - 0.25f);
                float fwd_ang = 0.32f + 0.42f * t + (h01(rng) - 0.5f) * 0.18f;
                simd::float3 pdir = simd::normalize(rgt * sf + tang * fwd_ang + fn * (0.10f + sf * tw));
                simd::float3 pwid = simd::normalize(simd::cross(fn, pdir));
                simd::float3 pn = simd::normalize(fn + rgt * (sf * 0.24f) + pwid * 0.14f);
                // Multi-point lanceolate leaflet (base -> mid-lobe -> outer-lobe -> pointed tip, never flat triangle)
                simd::float3 m1 = c0 + pdir * (pin_len * 0.38f) + fn * (pin_w * 0.36f);
                simd::float3 m2 = c0 + pdir * (pin_len * 0.72f) + fn * (pin_w * 0.14f) - up * (pin_len * 0.08f);
                simd::float3 tip = c0 + pdir * pin_len - up * (pin_len * (0.24f + 0.14f * h01(rng)));
                uint32_t v0 = add_v(vs, c0, t * t, pn, ao_r, pin_part, 0.0f, t, 0.70f);
                uint32_t v1 = add_v(vs, m1 + pwid * pin_w, t * t, simd::normalize(pn + pwid * 0.40f), ao_r + 0.12f, pin_part, 0.4f, t, 0.84f);
                uint32_t v2 = add_v(vs, m1 - pwid * pin_w, t * t, simd::normalize(pn - pwid * 0.40f), ao_r + 0.12f, pin_part, 0.4f, t, 0.84f);
                uint32_t v3 = add_v(vs, m2 + pwid * (pin_w * 0.55f), t * t, simd::normalize(pn + pwid * 0.28f), ao_r + 0.18f, pin_part, 0.75f, t, 0.90f);
                uint32_t v4 = add_v(vs, m2 - pwid * (pin_w * 0.55f), t * t, simd::normalize(pn - pwid * 0.28f), ao_r + 0.18f, pin_part, 0.75f, t, 0.90f);
                uint32_t v5 = add_v(vs, tip, t * t, simd::normalize(pn - up * 0.20f), std::min(ao_r + 0.24f, 1.0f), pin_part, 1.0f, t, 0.95f);
                add_tri(idx, v0, v1, v2); add_quad(idx, v1, v3, v4, v2); add_tri(idx, v3, v5, v4);
            }
        }
    }
}

// 1. AAA Forest Clover (PROP_CLOVER): V-folded trifoliate leaflets (0 flat discs!), varied heights & lean
static void build_clover(uint32_t lod, std::vector<PropVertex>& vs, std::vector<uint32_t>& idx) {
    uint32_t rng = 0x2C70FE01u + lod * 131u;
    const uint32_t stems = (lod == 0) ? 16u : ((lod == 1) ? 10u : 5u);
    const uint32_t lsegs = (lod == 0) ? 6u  : ((lod == 1) ? 4u : 2u);

    for (uint32_t s = 0; s < stems; ++s) {
        float rad = (s == 0) ? 0.008f : (0.022f + 0.130f * std::sqrt(h01(rng)));
        float ang = kTau * ((float)s / (float)stems) + (h01(rng) - 0.5f) * 0.88f;
        float h   = 0.022f + 0.056f * h01(rng); // richer height variation
        float lean_x = (h01(rng) - 0.5f) * 0.048f, lean_z = (h01(rng) - 0.5f) * 0.048f;
        simd::float3 base = simd::make_float3(std::cos(ang) * rad, -0.016f, std::sin(ang) * rad);
        simd::float3 top  = simd::make_float3(base.x + lean_x, h, base.z + lean_z);

        if (lod < 2) {
            simd::float3 mid = (base + top) * 0.5f + simd::make_float3(lean_x * 0.30f, 0.006f, lean_z * 0.30f);
            add_tube(vs, idx, {base, mid, top}, {0.0022f, 0.0018f, 0.0013f}, 3u, 0.0f, 0.35f, 0.32f, 0.3f);
        }

        float leaf_yaw0 = h01(rng) * kTau;
        float leaf_r = (0.021f + 0.014f * h01(rng)) * ((lod == 2) ? 1.18f : 1.0f);
        for (uint32_t lf = 0; lf < 3u; ++lf) {
            float ly = leaf_yaw0 + (float)lf * (kTau / 3.0f) + (h01(rng) - 0.5f) * 0.24f;
            simd::float3 lfwd = simd::make_float3(std::cos(ly), 0.0f, std::sin(ly));
            simd::float3 lrgt = simd::make_float3(-lfwd.z, 0.0f, lfwd.x);
            simd::float3 lup  = simd::normalize(simd::make_float3(lean_x * 3.2f, 1.0f, lean_z * 3.2f));
            float tilt_down = 0.16f + 0.22f * h01(rng);
            float v_fold = 0.30f + 0.16f * h01(rng); // pronounced gentle V-fold along midrib!

            // Midrib base + midrib midpoint (creates real 3D V-crease instead of flat fan)
            simd::float3 p_base = top + lfwd * (leaf_r * 0.08f);
            simd::float3 p_mid  = top + lfwd * (leaf_r * 0.58f) - lup * (leaf_r * tilt_down * 0.65f);
            uint32_t c_id = add_v(vs, p_base, 0.45f, lup, 0.58f, 1.0f, 0.0f, 0.0f, 0.72f);
            uint32_t m_id = add_v(vs, p_mid,  0.50f, lup, 0.76f, 1.0f, 0.52f, 0.0f, 0.80f);
            uint32_t prev = 0;
            for (uint32_t k = 0; k <= lsegs; ++k) {
                float u = (float)k / (float)lsegs;
                float a = (u - 0.5f) * 2.38f;
                float sa = std::sin(a), ca = std::cos(a), lat = std::fabs(sa);
                float notch = 1.0f - 0.16f * std::exp(-a * a * 11.0f);
                float r_a = leaf_r * (0.72f + 0.36f * ca) * notch;
                // Lift lateral lobes upward into a gentle V-fold!
                float fold_lift = r_a * lat * v_fold;
                simd::float3 pt = top + lfwd * (r_a * ca + leaf_r * 0.34f)
                                + lrgt * (r_a * sa) + lup * (fold_lift - r_a * tilt_down);
                simd::float3 nn = simd::normalize(lup - lrgt * ((sa >= 0.0f ? 1.0f : -1.0f) * v_fold * 0.85f) + lfwd * 0.18f);
                // Store pu = radial [1.0], pv = |lateral| for silvery V-chevron in shader
                uint32_t vid = add_v(vs, pt, 0.54f, nn, 0.88f, 1.0f, 1.0f, lat, 0.84f);
                if (k > 0) {
                    if (k <= lsegs / 2u || k > (lsegs + 1u) / 2u) add_tri(idx, m_id, prev, vid);
                    else add_tri(idx, m_id, prev, vid);
                    if (k == 1u) add_tri(idx, c_id, prev, m_id);
                    if (k == lsegs) add_tri(idx, c_id, m_id, vid);
                }
                prev = vid;
            }
        }
    }
}

// 2. AAA Forest Mushroom Cluster (PROP_MUSHROOM): Campanulate asymmetric wavy cap, radial gills, curved stem
static void build_mushroom(uint32_t lod, std::vector<PropVertex>& vs, std::vector<uint32_t>& idx) {
    uint32_t rng = 0x3A5B8C01u + lod * 73u;
    const uint32_t count = (lod == 0) ? 5u : ((lod == 1) ? 3u : 2u);
    const uint32_t segs  = (lod == 0) ? 16u : ((lod == 1) ? 10u : 6u);

    for (uint32_t m = 0; m < count; ++m) {
        float sc  = (m == 0) ? 1.05f : (0.46f + 0.40f * h01(rng));
        float off = (m == 0) ? 0.0f  : (0.026f + 0.044f * h01(rng));
        float ang = (float)m * 2.15f + h01(rng) * 0.65f;
        float h   = (0.072f + 0.042f * h01(rng)) * sc;
        float cr  = (0.032f + 0.018f * h01(rng)) * sc;
        float lean = (m == 0) ? 0.014f : (0.026f * sc);
        simd::float3 dir = simd::make_float3(std::cos(ang), 0.0f, std::sin(ang));
        simd::float3 b0 = dir * off + simd::make_float3(0.0f, -0.014f, 0.0f);
        simd::float3 b1 = b0 + dir * (lean * 0.42f) + simd::make_float3(0.0f, h * 0.56f, 0.0f);
        simd::float3 b2 = b0 + dir * lean + simd::make_float3(0.0f, h, 0.0f);

        add_tube(vs, idx, {b0, b1, b2}, {cr * 0.30f, cr * 0.19f, cr * 0.15f}, (lod == 0) ? 6u : 4u, 0.0f, 0.05f, 0.36f, 0.22f);

        // Campanulate (bell-shaped) cap with subtle umbo peak & wavy asymmetric margin
        float tilt_x = (h01(rng) - 0.5f) * 0.22f, tilt_z = (h01(rng) - 0.5f) * 0.22f;
        simd::float3 cap_c = b2 + simd::make_float3(0.0f, cr * 0.56f, 0.0f);
        uint32_t apex = add_v(vs, cap_c, 0.07f, simd::normalize(simd::make_float3(tilt_x, 1.0f, tilt_z)), 1.0f, 1.0f, 0.0f, 0.0f, 0.26f);
        uint32_t gill_c = add_v(vs, b2 - simd::make_float3(0.0f, cr * 0.04f, 0.0f), 0.05f, simd::make_float3(0, -1, 0), 0.24f, 2.0f, 0.0f, 0.0f, 0.08f);

        const uint32_t rings = (lod == 0) ? 4u : 2u;
        uint32_t rbase = (uint32_t)vs.size();
        for (uint32_t r = 1; r <= rings; ++r) {
            float fr = (float)r / (float)rings;
            // Campanulate profile: steep bell slope near umbo, flared wavy rim at fr -> 1
            float rr = cr * (0.28f * fr + 0.78f * std::sin(fr * kPi * 0.54f));
            float yy = cr * (0.56f * std::exp(-fr * fr * 2.1f) - 0.06f * fr * fr);
            for (uint32_t s = 0; s < segs; ++s) {
                float a = kTau * (float)s / (float)segs;
                float wob_r = 1.0f + 0.11f * std::sin(a * 3.0f + (float)m * 1.7f) + 0.06f * std::cos(a * 5.0f - (float)m);
                float wob_y = cr * 0.09f * fr * fr * std::sin(a * 4.0f + (float)m * 2.3f);
                float px = std::cos(a) * rr * wob_r, pz = std::sin(a) * rr * wob_r;
                simd::float3 dp = simd::make_float3(px, yy + wob_y + px * tilt_x + pz * tilt_z, pz);
                simd::float3 nn = simd::normalize(simd::make_float3(std::cos(a) * fr * 1.15f + tilt_x, 1.0f - fr * 0.62f, std::sin(a) * fr * 1.15f + tilt_z));
                add_v(vs, b2 + dp, 0.07f, nn, 0.52f + 0.48f * (1.0f - fr * 0.5f), 1.0f, fr, (float)s / (float)segs, 0.32f);
            }
        }
        for (uint32_t s = 0; s < segs; ++s) add_tri(idx, apex, rbase + s, rbase + (s + 1) % segs);
        for (uint32_t r = 0; r < rings - 1; ++r)
            for (uint32_t s = 0; s < segs; ++s) {
                uint32_t sn = (s + 1) % segs;
                add_quad(idx, rbase + r * segs + s, rbase + r * segs + sn,
                         rbase + (r + 1) * segs + sn, rbase + (r + 1) * segs + s);
            }
        uint32_t rim = rbase + (rings - 1) * segs;
        uint32_t g_rim = (uint32_t)vs.size();
        for (uint32_t s = 0; s < segs; ++s) {
            PropVertex rv = vs[rim + s];
            simd::float3 gp = b2 + (rv.pos_wind.xyz - b2) * 0.94f - simd::make_float3(0.0f, cr * 0.035f, 0.0f);
            add_v(vs, gp, 0.06f, simd::make_float3(0, -1, 0), 0.32f, 2.0f, 1.0f, (float)s / (float)segs, 0.10f);
        }
        for (uint32_t s = 0; s < segs; ++s) add_tri(idx, gill_c, g_rim + (s + 1) % segs, g_rim + s);
    }
}

// 3. AAA Forest Wildflower Cluster (PROP_WILDFLOWER): Arched stems, cupped translucent petals, warm center
static void build_wildflower(uint32_t lod, std::vector<PropVertex>& vs, std::vector<uint32_t>& idx) {
    uint32_t rng = 0x4F10BE01u + lod * 61u;
    const uint32_t blooms = (lod == 0) ? 5u : ((lod == 1) ? 3u : 1u);

    for (uint32_t lf = 0; lf < 4u; ++lf) {
        float a = (float)lf * (kTau / 4.0f) + 0.35f;
        simd::float3 fd = simd::make_float3(std::cos(a), 0.18f, std::sin(a));
        simd::float3 rt = simd::make_float3(-fd.z, 0.0f, fd.x), n = simd::make_float3(0, 1, 0);
        uint32_t v0 = add_v(vs, simd::make_float3(0, 0.004f, 0), 0.1f, n, 0.44f, 1.0f, 0.0f, 0.2f, 0.6f);
        uint32_t v1 = add_v(vs, fd * 0.034f + rt * 0.015f, 0.25f, n, 0.78f, 1.0f, 0.5f, 0.2f, 0.7f);
        uint32_t v2 = add_v(vs, fd * 0.034f - rt * 0.015f, 0.25f, n, 0.78f, 1.0f, 0.5f, 0.2f, 0.7f);
        uint32_t v3 = add_v(vs, fd * 0.066f - simd::make_float3(0, 0.008f, 0), 0.35f, n, 0.88f, 1.0f, 1.0f, 0.2f, 0.75f);
        add_tri(idx, v0, v1, v3); add_tri(idx, v0, v3, v2);
    }

    for (uint32_t b = 0; b < blooms; ++b) {
        float ang = (float)b * 2.38f + h01(rng) * 0.55f;
        float h = 0.080f + 0.068f * h01(rng);
        simd::float3 dir = simd::make_float3(std::cos(ang), 0.0f, std::sin(ang));
        float arch_r = 0.024f + 0.026f * (float)b;
        simd::float3 p0 = dir * (arch_r * 0.25f) + simd::make_float3(0, -0.012f, 0);
        simd::float3 p1 = dir * (arch_r * 0.62f) + simd::make_float3(0, h * 0.62f, 0);
        simd::float3 p2 = dir * arch_r + simd::make_float3(0, h, 0);
        add_tube(vs, idx, {p0, p1, p2}, {0.0019f, 0.0015f, 0.0012f}, 3u, 0.0f, 0.68f, 0.40f, 0.35f);

        float cr = 0.0058f;
        uint32_t cc = add_v(vs, p2 + simd::make_float3(0, cr * 0.7f, 0), 0.76f, simd::make_float3(0, 1, 0), 1.0f, 3.0f, 0.5f, 0.5f, 0.45f);
        uint32_t cb = (uint32_t)vs.size();
        for (uint32_t s = 0; s < 5u; ++s) {
            float a = kTau * (float)s / 5.0f;
            add_v(vs, p2 + simd::make_float3(std::cos(a) * cr, 0.001f, std::sin(a) * cr), 0.76f,
                  simd::make_float3(std::cos(a) * 0.4f, 0.9f, std::sin(a) * 0.4f), 0.92f, 3.0f, 0.5f, 0.5f, 0.45f);
        }
        for (uint32_t s = 0; s < 5u; ++s) add_tri(idx, cc, cb + s, cb + (s + 1) % 5u);

        // 5 gently cupped/curved translucent petals
        float pl = 0.023f + 0.007f * h01(rng), pw = pl * 0.46f;
        for (uint32_t p = 0; p < 5u; ++p) {
            float a = kTau * (float)p / 5.0f + (float)b * 0.42f;
            simd::float3 fd = simd::make_float3(std::cos(a), 0.34f, std::sin(a));
            simd::float3 rt = simd::make_float3(-std::sin(a), 0.0f, std::cos(a));
            simd::float3 n_cup = simd::normalize(simd::make_float3(-std::cos(a) * 0.28f, 1.0f, -std::sin(a) * 0.28f));
            uint32_t v0 = add_v(vs, p2 + fd * 0.003f, 0.76f, n_cup, 0.76f, 2.0f, 0.0f, 0.0f, 0.86f);
            uint32_t v1 = add_v(vs, p2 + fd * (pl * 0.56f) + rt * pw + simd::make_float3(0, 0.0025f, 0), 0.80f, n_cup, 0.96f, 2.0f, 0.58f, 0.0f, 0.95f);
            uint32_t v2 = add_v(vs, p2 + fd * (pl * 0.56f) - rt * pw + simd::make_float3(0, 0.0025f, 0), 0.80f, n_cup, 0.96f, 2.0f, 0.58f, 0.0f, 0.95f);
            uint32_t v3 = add_v(vs, p2 + fd * pl - simd::make_float3(0, 0.0015f, 0), 0.84f, simd::normalize(n_cup + fd * 0.25f), 1.00f, 2.0f, 1.0f, 0.0f, 0.98f);
            add_tri(idx, v0, v1, v3); add_tri(idx, v0, v3, v2);
        }
    }
}

// 4. Fallen Forest Twig (PROP_TWIG)
static void build_twig(uint32_t lod, std::vector<PropVertex>& vs, std::vector<uint32_t>& idx) {
    uint32_t rng = 0x5B7A1201u + lod * 43u;
    const uint32_t sides = (lod == 0) ? 6u : ((lod == 1) ? 5u : 4u), segs = (lod == 0) ? 6u : 4u;
    std::vector<simd::float3> pts; std::vector<float> rads;
    for (uint32_t i = 0; i <= segs; ++i) {
        float t = (float)i / (float)segs;
        pts.push_back(simd::make_float3((t - 0.5f) * 0.34f, 0.010f + std::sin(t * kPi) * 0.011f,
                                       std::sin(t * kPi) * 0.038f + (h01(rng) - 0.5f) * 0.012f));
        rads.push_back(0.0155f * (1.0f - 0.40f * t));
    }
    add_tube(vs, idx, pts, rads, sides, 0.0f, 0.0f, 0.58f, 0.0f);
    if (lod < 2) {
        simd::float3 j = pts[segs / 2];
        add_tube(vs, idx, {j, j + simd::make_float3(0.045f, 0.010f, 0.036f), j + simd::make_float3(0.095f, 0.016f, 0.072f)},
                 {0.0068f, 0.0046f, 0.0024f}, (lod == 0) ? 5u : 4u, 0.0f, 0.0f, 0.65f, 0.0f);
    }
}

// 5. Cleaved Forest Pebbles (PROP_PEBBLE)
static void build_pebble(uint32_t lod, std::vector<PropVertex>& vs, std::vector<uint32_t>& idx) {
    uint32_t rng = 0x6D9E3401u + lod * 89u;
    const uint32_t count = (lod == 0) ? 3u : ((lod == 1) ? 2u : 1u);
    const uint32_t rings = (lod == 0) ? 4u : 3u, segs = (lod == 0) ? 8u : ((lod == 1) ? 6u : 5u);
    simd::float3 c0 = simd::normalize(simd::make_float3(0.7f, 0.5f, 0.4f));
    simd::float3 c1 = simd::normalize(simd::make_float3(-0.6f, 0.65f, -0.35f));
    simd::float3 c2 = simd::normalize(simd::make_float3(0.2f, 0.45f, -0.82f));
    for (uint32_t p = 0; p < count; ++p) {
        float sc = (p == 0) ? 1.0f : (0.50f + 0.30f * h01(rng)), ang = (float)p * 2.4f + 0.3f;
        simd::float3 ctr = (p == 0) ? simd::make_float3(0.0f, 0.012f, 0.0f)
                                    : simd::make_float3(std::cos(ang) * 0.068f, 0.008f * sc, std::sin(ang) * 0.068f);
        simd::float3 ext = simd::make_float3(0.044f, 0.024f, 0.034f) * sc;
        uint32_t base = (uint32_t)vs.size();
        for (uint32_t r = 0; r <= rings; ++r) {
            float phi = kPi * (float)r / (float)rings;
            for (uint32_t s = 0; s < segs; ++s) {
                float th = kTau * (float)s / (float)segs;
                simd::float3 d = simd::make_float3(std::sin(phi) * std::cos(th), std::cos(phi), std::sin(phi) * std::sin(th));
                float rad = 1.0f;
                float d0 = simd::dot(d, c0); if (d0 > 0.58f) rad *= 0.82f + (0.58f / d0) * 0.18f;
                float d1 = simd::dot(d, c1); if (d1 > 0.55f) rad *= 0.80f + (0.55f / d1) * 0.20f;
                float d2 = simd::dot(d, c2); if (d2 > 0.60f) rad *= 0.84f + (0.60f / d2) * 0.16f;
                rad *= 0.88f + 0.20f * std::sin(d.x * 5.2f + (float)p * 1.9f) * std::cos(d.z * 4.7f);
                simd::float3 pos = ctr + simd::make_float3(d.x * ext.x, d.y * ext.y, d.z * ext.z) * rad;
                if (pos.y < -0.008f) pos.y = -0.008f;
                add_v(vs, pos, 0.0f, d, 0.42f + 0.58f * std::max(0.0f, d.y * 0.5f + 0.5f), 3.0f, (float)s / (float)segs, (float)p * 0.33f, 0.0f);
            }
        }
        for (uint32_t r = 0; r < rings; ++r)
            for (uint32_t s = 0; s < segs; ++s) {
                uint32_t sn = (s + 1) % segs;
                add_quad(idx, base + r * segs + s, base + r * segs + sn,
                         base + (r + 1) * segs + sn, base + (r + 1) * segs + s);
            }
    }
}

} // namespace propgen

#include "biome_natural_mesh.hpp"

static inline PropMeshLibrary build_procedural_prop_library() {
    PropMeshLibrary lib;
    lib.vertices.reserve(16384);
    lib.indices.reserve(32768);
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
            else if (arch == 5) propgen::build_pebble(lod, local_v, local_i);
            else if (arch == 6) propgen::build_fallen_log(lod, local_v, local_i);
            else propgen::build_boulder(lod, local_v, local_i);
            lib.vertices.insert(lib.vertices.end(), local_v.begin(), local_v.end());
            lib.indices.insert(lib.indices.end(), local_i.begin(), local_i.end());
            lib.ranges[b] = { (uint32_t)local_i.size(), idx_start, base_v, arch };
        }
    }
    return lib;
}
