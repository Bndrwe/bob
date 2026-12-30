// Bob Unified Forest + Biome Onda 3C Understory — CPU Ecology, Exclusion Circles & LOD Bucketing
// Reuses biome/biome_props_mesh.hpp (read-only) for all 8 Onda 3C botanical prop species.
// License: MIT / Apache-2.0.
#pragma once

#include "forest_math.hpp"
#include "biome_props_mesh.hpp"
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <simd/simd.h>
#include <vector>

static constexpr uint32_t kPropMatSize      = 512u;
static constexpr uint32_t kMaxGrassPerTier  = 49152u;
static constexpr uint32_t kGrassNumTiers    = 2u;
static constexpr uint32_t kMaxExclusions    = 512u;
static constexpr uint32_t kLooseLeafCount   = 4096u;
static constexpr uint32_t kMaxPropsTotal    = 2400u;

struct GrassIndirectArgs {
    uint32_t vertexCount, instanceCount, vertexStart, baseInstance;
};

struct ForestGrassBlade {
    simd::float4 pos_height;        // xyz = world root, w = height_m
    simd::float4 root_alb_width;    // rgb = floor tint, w = base width_m
    simd::float4 gnorm_bend;        // xyz = ground normal, w = bezier bend
    simd::float4 yaw_tilt_tint_dry; // x = yaw, y = tilt, z = prof+tint, w = clump_d+dry
};

struct GrassScatterParams {
    simd::int4   base_cell_dims;    // xy = snapped world cell origin, zw = grid_w, grid_h
    simd::float4 cell_dist_tier;    // x = cell_m, y = min_dist, z = max_dist, w = tier_id
    simd::uint4  cfg_excl_seed;     // x = max_per_tier, y = excl_count, z = seed, w = pad
    simd::float4 frustum_planes[6];
};

struct ForestPropInstance {
    simd::float4 pos_scale;         // xyz = world pos (embedded), w = uniform scale
    simd::float4 gnorm_yaw;         // xyz = aligned up normal, w = yaw radians
    simd::float4 root_alb_tint;     // rgb = floor tint, w = per-instance tint [0..1]
    simd::float4 arch_var_wet;      // x = arch [0..7], y = moist, z = sun, w = rnd
};

struct ForestLooseLeaf {
    simd::float4 pos_yaw;           // xyz = world pos, w = yaw
    simd::float4 rot_size_seed;     // x = pitch, y = roll, z = size_m, w = color_seed
};

struct PropMatBakeParams {
    uint32_t tex_size, seed, mat_id, _pad0;
};

struct PropBucketSpan {
    uint32_t offset, count;
};

struct ForestUnderstoryData {
    PropMeshLibrary                 prop_meshes;
    std::vector<ForestPropInstance> all_props;
    std::vector<ForestLooseLeaf>    loose_leaves;
    std::vector<simd::float4>       exclusions; // xyz = (x, z, radius), w = kind (0=trunk, 1=log, 2=boulder)
};

static inline bool inside_any_exclusion(const std::vector<simd::float4>& excl, float x, float z, float extra_r) {
    for (const auto& e : excl) {
        float dx = x - e.x, dz = z - e.y;
        float r = e.z + extra_r;
        if (dx * dx + dz * dz < r * r) return true;
    }
    return false;
}

static inline simd::float3 estimate_floor_tint(float x, float z) {
    float glade_x = x - 1.2f * std::sin(z * 0.08f);
    float glade = std::exp(-(glade_x * glade_x) / 28.0f);
    float m = 0.5f + 0.5f * std::sin(x * 0.44f + 3.1f) * std::cos(z * 0.44f + 7.4f);
    float moss = std::clamp((m + 0.25f * glade - 0.45f) * 2.0f, 0.0f, 1.0f);
    simd::float3 litter = simd::make_float3(0.055f, 0.036f, 0.018f);
    simd::float3 mossy  = simd::make_float3(0.030f, 0.068f, 0.015f);
    return litter * (1.0f - moss * 0.65f) + mossy * (moss * 0.65f);
}

static inline ForestUnderstoryData build_forest_understory(const std::vector<TreeInstance>& trees, uint32_t seed) {
    ForestUnderstoryData ud;
    ud.prop_meshes = build_procedural_prop_library();
    ud.exclusions.reserve(kMaxExclusions);
    ud.all_props.reserve(kMaxPropsTotal);

    // 1. Register tree trunk + root-flare exclusion circles (0 grass blades pierce trunks!)
    for (const TreeInstance& t : trees) {
        if (ud.exclusions.size() >= kMaxExclusions - 64u) break;
        uint32_t sp = (uint32_t)(t.yaw_lean_seed_sp.w + 0.5f);
        float base_r = (sp == 0u) ? 0.88f : ((sp == 1u) ? 0.72f : 0.52f);
        ud.exclusions.push_back(simd::make_float4(t.pos_scale.x, t.pos_scale.z, base_r * t.pos_scale.w, 0.0f));
    }

    ForestRng rng(seed + 31337u);

    auto add_prop = [&](uint32_t arch, float x, float z, float sc, float yaw, float embed, float align_w) {
        if (ud.all_props.size() >= kMaxPropsTotal) return;
        float y = forest_terrain_y(x, z) - embed;
        simd::float3 gn = forest_terrain_normal(x, z);
        simd::float3 up_n = simd::normalize(simd::make_float3(0.0f, 1.0f, 0.0f) * (1.0f - align_w) + gn * align_w);
        simd::float3 ft = estimate_floor_tint(x, z);
        ForestPropInstance p;
        p.pos_scale     = simd::make_float4(x, y, z, sc);
        p.gnorm_yaw     = simd::make_float4(up_n.x, up_n.y, up_n.z, yaw);
        p.root_alb_tint = simd::make_float4(ft.x, ft.y, ft.z, rng.next_f());
        p.arch_var_wet  = simd::make_float4((float)arch, rng.range(0.45f, 0.85f), rng.range(0.35f, 0.85f), rng.next_f());
        ud.all_props.push_back(p);
    };

    auto add_fallen_log = [&](float x, float z, float sc, float yaw, bool with_mushrooms) {
        add_prop(6u, x, z, sc, yaw, 0.032f, 0.88f);
        float cx = std::cos(yaw), sx = std::sin(yaw);
        float px = -sx, pz = cx;
        // 3 exclusion circles along fallen log spine so grass hugs the log instead of piercing it
        for (int k = -1; k <= 1; ++k) {
            if (ud.exclusions.size() < kMaxExclusions) {
                float along = (float)k * 0.48f * sc;
                ud.exclusions.push_back(simd::make_float4(x + cx * along, z + sx * along, 0.24f * sc, 1.0f));
            }
        }
        if (with_mushrooms) {
            for (int m = 0; m < 4; ++m) {
                float along = rng.range(-0.58f, 0.58f) * sc;
                float side = (m % 2 == 0) ? 1.0f : -1.0f;
                float mx = x + cx * along + px * (side * rng.range(0.16f, 0.28f) * sc);
                float mz = z + sx * along + pz * (side * rng.range(0.16f, 0.28f) * sc);
                add_prop(2u, mx, mz, rng.range(1.15f, 1.75f), rng.range(0.0f, 6.283f), 0.008f, 0.25f);
            }
        }
    };

    auto add_boulder = [&](float x, float z, float sc, float yaw) {
        add_prop(7u, x, z, sc, yaw, 0.045f, 0.65f);
        if (ud.exclusions.size() < kMaxExclusions) {
            ud.exclusions.push_back(simd::make_float4(x, z, 0.36f * sc, 2.0f));
        }
    };

    // 2. Hero Foreground Ecological Vignette (Hero Oak #0 at -2.45, -5.35 + sunlit glade)
    // Mossy fallen log right beside Hero Oak #0 buttress roots (visible in closeup & interior)
    add_fallen_log(-1.05f, -5.65f, 1.08f, 0.68f, true);
    add_fallen_log( 2.35f, -9.80f, 1.22f, 2.28f, true);
    add_fallen_log(-3.25f, -11.4f, 1.15f, 1.18f, true);
    add_fallen_log( 1.95f, -15.8f, 1.26f, 0.42f, true);
    add_fallen_log(-2.10f, -17.2f, 1.18f, 2.65f, true);

    // Mushrooms clustered tightly in Hero Oak #0's damp root buttress crevices (closeup hero!)
    const float hero_mush[][3] = {
        {-1.70f,-4.78f,1.45f}, {-2.02f,-4.45f,1.28f}, {-2.78f,-4.48f,1.38f},
        {-1.62f,-5.22f,1.22f}, {-2.98f,-4.92f,1.32f}, {-1.38f,-5.32f,1.52f},
        {-0.82f,-5.88f,1.36f}, {-0.62f,-5.28f,1.24f}, { 3.15f,-8.35f,1.40f},
        { 3.55f,-8.05f,1.25f}
    };
    for (auto& m : hero_mush) add_prop(2u, m[0], m[1], m[2], rng.range(0.0f, 6.283f), 0.008f, 0.22f);

    // Geological cleaved granite boulders with moss along glade banks
    add_boulder(-3.65f, -3.95f, 1.18f, 0.85f);
    add_boulder( 2.55f, -6.50f, 1.32f, 2.10f);
    add_boulder(-1.85f, -12.8f, 1.42f, 1.40f);
    add_boulder( 2.10f, -13.6f, 1.28f, 3.85f);
    add_boulder(-4.25f, -7.85f, 1.35f, 4.70f);
    add_boulder( 4.15f, -4.45f, 1.12f, 5.20f);

    // Onda 3C Lanceolate Ferns (with dry lower fronds!) hugging Hero Oak #0, fallen logs & glade edges
    const float hero_ferns[][3] = {
        {-3.48f,-5.05f,1.18f}, {-1.58f,-6.58f,1.06f}, {-3.30f,-6.42f,1.26f}, {-4.10f,-3.25f,1.22f},
        {-0.42f,-6.28f,0.96f}, {-2.85f,-3.85f,0.88f}, { 2.75f,-7.95f,1.10f}, { 4.55f,-7.55f,1.24f},
        { 3.20f,-5.15f,1.08f}, { 4.30f,-4.05f,1.18f}, {-2.15f,-9.95f,1.14f}, {-4.05f,-9.25f,1.28f},
        { 2.45f,-11.2f,1.12f}, { 4.45f,-11.9f,1.25f}, {-1.45f,-14.0f,1.16f}, { 1.75f,-15.2f,1.18f},
        {-3.55f,-15.8f,1.26f}, { 3.65f,-16.5f,1.22f}, {-0.55f,-17.8f,1.18f}, {-2.55f,-19.0f,1.22f}
    };
    for (auto& fn : hero_ferns) add_prop(0u, fn[0], fn[1], fn[2], rng.range(0.0f, 6.283f), 0.026f, 0.25f);

    // Onda 3C V-Clover patches (silvery chevron) framing root apron & sunlit glade borders
    const float hero_clover[][3] = {
        {-1.42f,-4.45f,1.35f}, {-2.15f,-3.95f,1.25f}, {-0.88f,-4.78f,1.42f}, {-1.05f,-3.85f,1.28f},
        {-1.85f,-3.55f,1.20f}, {-0.45f,-4.25f,1.30f}, { 0.85f,-5.40f,1.35f}, { 1.55f,-6.20f,1.40f},
        { 1.85f,-7.30f,1.32f}, {-1.25f,-7.45f,1.38f}, {-0.65f,-8.35f,1.28f}, { 1.15f,-8.95f,1.35f},
        {-1.55f,-8.85f,1.30f}, { 0.45f,-10.2f,1.32f}, {-0.85f,-11.2f,1.35f}, { 1.35f,-12.0f,1.28f}
    };
    for (auto& cl : hero_clover) add_prop(1u, cl[0], cl[1], cl[2], rng.range(0.0f, 6.283f), 0.010f, 0.65f);

    // 3. Ecological Forest-Wide Scatter around canopy trunks & sunlit glade (out to 44m)
    for (size_t i = 0; i < trees.size(); ++i) {
        float tx = trees[i].pos_scale.x, tz = trees[i].pos_scale.z, tsc = trees[i].pos_scale.w;
        if (tz < -44.0f || tz > 8.0f || std::abs(tx) > 28.0f) continue;
        float dist_cam = std::sqrt(tx * tx + (tz - 2.0f) * (tz - 2.0f));
        if (dist_cam > 44.0f) continue;

        // 1-2 lanceolate ferns beside nearby canopy trunks
        int nf = (dist_cam < 22.0f) ? 2 : 1;
        for (int k = 0; k < nf; ++k) {
            if (rng.next_f() > 0.68f) continue;
            float a = rng.range(0.0f, 6.283f), d = rng.range(1.05f, 2.15f) * tsc;
            float px = tx + std::cos(a) * d, pz = tz + std::sin(a) * d;
            if (!inside_any_exclusion(ud.exclusions, px, pz, 0.12f))
                add_prop(0u, px, pz, rng.range(0.78f, 1.30f), rng.range(0.0f, 6.283f), 0.026f, 0.25f);
        }
        // Damp mushrooms tucked against trunk buttress bases
        if (dist_cam < 24.0f && rng.next_f() < 0.65f) {
            float a = rng.range(0.0f, 6.283f), d = rng.range(0.88f, 1.32f) * tsc;
            add_prop(2u, tx + std::cos(a) * d, tz + std::sin(a) * d, rng.range(1.05f, 1.60f), rng.range(0.0f, 6.283f), 0.008f, 0.22f);
        }
        // Occasional fallen log or mossy boulder near midground trunks
        if (i >= 4 && dist_cam > 8.0f && dist_cam < 34.0f && rng.next_f() < 0.18f) {
            float a = rng.range(0.0f, 6.283f), d = rng.range(1.8f, 3.2f);
            float px = tx + std::cos(a) * d, pz = tz + std::sin(a) * d;
            if (!inside_any_exclusion(ud.exclusions, px, pz, 0.55f)) {
                if (rng.next_f() < 0.48f) add_fallen_log(px, pz, rng.range(0.85f, 1.35f), rng.range(0.0f, 6.283f), dist_cam < 20.0f);
                else                      add_boulder(px, pz, rng.range(0.75f, 1.45f), rng.range(0.0f, 6.283f));
            }
        }
    }

    // Scatter V-clover, wildflowers, twigs, and pebbles along the sunlit glade & foreground forest floor
    for (int i = 0; i < 620 && ud.all_props.size() < kMaxPropsTotal; ++i) {
        float z = rng.range(-30.0f, 3.5f);
        float glade_c = 1.2f * std::sin(z * 0.08f);
        float x = glade_c + rng.range(-12.0f, 12.0f);
        if (std::abs(x - 0.35f) < 0.9f && z > 0.5f) continue; // keep camera lens clear
        if (inside_any_exclusion(ud.exclusions, x, z, 0.08f)) continue;
        float r = rng.next_f();
        float glade_d = std::abs(x - glade_c);
        if (r < 0.34f && glade_d < 8.0f) {
            add_prop(1u, x, z, rng.range(0.95f, 1.50f), rng.range(0.0f, 6.283f), 0.010f, 0.65f); // V-clover
        } else if (r < 0.50f && glade_d < 4.8f && z > -22.0f) {
            add_prop(3u, x, z, rng.range(0.90f, 1.35f), rng.range(0.0f, 6.283f), 0.008f, 0.25f); // Sunlit wildflowers
        } else if (r < 0.72f) {
            add_prop(4u, x, z, rng.range(0.90f, 1.70f), rng.range(0.0f, 6.283f), 0.010f, 0.85f); // Twigs
        } else if (r < 0.90f) {
            add_prop(5u, x, z, rng.range(0.75f, 1.45f), rng.range(0.0f, 6.283f), 0.010f, 0.82f); // Pebbles
        } else if (glade_d > 1.8f) {
            add_prop(0u, x, z, rng.range(0.75f, 1.25f), rng.range(0.0f, 6.283f), 0.026f, 0.25f); // Extra ferns
        }
    }

    // 4. Layer 3B Loose Fallen Leaves (4,096 V-folded 3D dry leaves on forest floor, respecting exclusions)
    ud.loose_leaves.reserve(kLooseLeafCount);
    uint32_t attempts = 0u;
    while (ud.loose_leaves.size() < kLooseLeafCount && attempts < kLooseLeafCount * 3u) {
        ++attempts;
        float u = rng.next_f();
        float x, z;
        if (u < 0.28f) {
            // Concentrated around Hero Oak #0 roots & closeup foreground
            float a = rng.range(0.0f, 6.283f), r = std::sqrt(rng.next_f()) * 4.8f;
            x = -2.1f + std::cos(a) * r; z = -5.2f + std::sin(a) * r;
        } else if (u < 0.72f) {
            // Sunlit glade corridor & midground floor
            z = rng.range(-22.0f, 2.5f);
            x = 1.2f * std::sin(z * 0.08f) + rng.range(-7.5f, 7.5f);
        } else {
            // Wider forest floor out to 32m
            z = rng.range(-32.0f, 4.0f);
            x = rng.range(-18.0f, 18.0f);
        }
        if (inside_any_exclusion(ud.exclusions, x, z, -0.08f)) continue;
        float y = forest_terrain_y(x, z) + 0.006f;
        ForestLooseLeaf lf;
        lf.pos_yaw       = simd::make_float4(x, y, z, rng.range(0.0f, 6.283185f));
        lf.rot_size_seed = simd::make_float4(rng.range(-0.16f, 0.16f), rng.range(-0.16f, 0.16f),
                                             rng.range(0.032f, 0.062f), rng.next_f());
        ud.loose_leaves.push_back(lf);
    }

    return ud;
}

static inline void cull_and_bucket_props(
    const ForestUnderstoryData& ud, simd::float3 eye, const simd::float4x4& vp, bool for_shadow,
    ForestPropInstance* dst_buf, PropBucketSpan* spans,
    uint32_t& out_vis_props, uint32_t& out_prop_tris, uint32_t& out_draw_calls
) {
    Frustum fr = extract_frustum(vp);
    std::vector<ForestPropInstance> buckets[kNumPropBuckets];
    uint32_t vis = 0u;
    for (const ForestPropInstance& p : ud.all_props) {
        uint32_t arch = (uint32_t)(p.arch_var_wet.x + 0.5f);
        if (for_shadow && arch != 0u && arch != 6u && arch != 7u) continue; // ferns, logs, boulders cast shadows
        simd::float3 wp = simd::make_float3(p.pos_scale.x, p.pos_scale.y, p.pos_scale.z);
        float dist = simd::length(wp - eye);
        float max_d = (arch <= 1u || arch >= 6u) ? 46.0f : 26.0f;
        if (for_shadow) max_d = std::min(max_d, 32.0f);
        if (dist > max_d) continue;
        float pad = (arch == 6u) ? 1.55f : ((arch == 0u || arch == 7u) ? 0.95f : 0.45f);
        if (!for_shadow && !sphere_in_frustum(fr, wp + simd::make_float3(0.0f, 0.25f, 0.0f), pad)) continue;
        uint32_t lod = (dist < 8.5f) ? 0u : ((dist < 22.0f) ? 1u : 2u);
        buckets[arch * kNumPropLods + lod].push_back(p);
        ++vis;
    }
    uint32_t cursor = 0u, tris = 0u, dc = 0u;
    for (uint32_t b = 0u; b < kNumPropBuckets; ++b) {
        spans[b].offset = cursor;
        spans[b].count  = (uint32_t)buckets[b].size();
        for (const auto& inst : buckets[b]) dst_buf[cursor++] = inst;
        if (!for_shadow && spans[b].count > 0u) {
            tris += (ud.prop_meshes.ranges[b].indexCount / 3u) * spans[b].count;
            ++dc;
        }
    }
    if (!for_shadow) { out_vis_props = vis; out_prop_tris = tris; out_draw_calls = dc; }
}
