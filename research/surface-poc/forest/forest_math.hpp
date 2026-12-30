// Bob Dense Closed-Canopy Forest PoC — Math, Terrain, Uniforms & Metrics
// License: MIT / Apache-2.0. Zero external dependencies.
#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <iomanip>
#include <simd/simd.h>
#include <string>
#include <vector>

static constexpr uint32_t kWidth          = 1920;
static constexpr uint32_t kHeight         = 1080;
static constexpr uint32_t kBarkAtlasSize  = 2048;
static constexpr uint32_t kFloorAtlasSize = 2048;
static constexpr uint32_t kLeafAtlasSize  = 1024;
static constexpr uint32_t kShadowSize     = 2048;
static constexpr uint32_t kGroundGridRes  = 160;
static constexpr float    kForestSpanM    = 112.0f;

static constexpr uint32_t kNumArchetypes  = 3; // 0=HeroOak, 1=SpreadOak, 2=TruePine (understory via Biome Onda 3C)
static constexpr uint32_t kNumLods        = 3; // 0=LOD0, 1=LOD1, 2=LOD2/Impostor
static constexpr uint32_t kNumBuckets     = kNumArchetypes * kNumLods;
static constexpr uint32_t kMaxTrees       = 360;

// Shared undulating forest floor heightfield (identical to forest_render.slang)
static inline float forest_terrain_y(float x, float z) {
    float h = 0.42f * std::sin(x * 0.055f + 0.4f) * std::cos(z * 0.052f - 0.3f)
            + 0.24f * std::sin(x * 0.12f - z * 0.09f + 1.1f)
            + 0.10f * std::cos(x * 0.24f + z * 0.21f);
    // Gentle sunlit mossy/leaf-litter glade hollow along z in [-28..+8], x near 0
    float glade_x = x - 1.2f * std::sin(z * 0.08f);
    float glade = std::exp(-(glade_x * glade_x) / 36.0f);
    // Subtle rolling rise in the far background for rich silhouette depth
    float back_rise = 0.028f * std::max(-z - 12.0f, 0.0f);
    return h * (1.0f - 0.35f * glade) - 0.18f * glade + back_rise;
}

static inline simd::float3 forest_terrain_normal(float x, float z) {
    const float e = 0.12f;
    float hx = forest_terrain_y(x + e, z) - forest_terrain_y(x - e, z);
    float hz = forest_terrain_y(x, z + e) - forest_terrain_y(x, z - e);
    return simd::normalize(simd::make_float3(-hx, 2.0f * e, -hz));
}

struct BakeParams {
    uint32_t tex_size;
    uint32_t seed;
    float    span_m;
    float    _pad0;
};

struct ForestUniforms {
    simd::float4x4 view_proj;
    simd::float4x4 light_view_proj;
    simd::float4   camera_pos_exp;   // xyz = eye, w = exposure
    simd::float4   camera_fwd_time;  // xyz = fwd, w = time_s
    simd::float4   light_dir_sun;    // xyz = sun dir (toward sun), w = sun_intensity
    simd::float4   light_col_amb;    // rgb = warm sun color, w = ambient_scale
    simd::float4   sky_right_aspect; // xyz = right, w = aspect
    simd::float4   sky_up_tanfov;    // xyz = up, w = tan(fov/2)
    simd::float4   wind_fog_cfg;     // xy = wind_dir, z = wind_strength, w = fog_density
    simd::float4   terrain_cfg;      // x = span_m, y = half_span, z = floor_tile_m, w = bark_tile_m
    simd::float4   hero_root_pos[4]; // xyz = foreground tree bases for floor Contact AO, w = radius
};

struct TreeInstance {
    simd::float4 pos_scale;          // xyz = world root pos, w = uniform scale
    simd::float4 yaw_lean_seed_sp;   // x = yaw_rad, y = lean_rad, z = seed01, w = species (0..3)
    simd::float4 tint_lod;           // rgb = foliage/bark tint, w = lod_fade (0..1; +fade-in, -fade-out)
    simd::float4 meta;               // x = height_m, y = crown_r, z = lod_id, w = unused
};

struct ForestVertex {
    simd::float4 pos_u;   // xyz = local pos, w = u
    simd::float4 norm_v;  // xyz = normal, w = v
    simd::float4 tang_ao; // xyz = tangent, w = ao [0..1]
    simd::float4 color0;  // r = root_lock/trunk_sway, g = branch_flutter, b = cluster_id01, a = card_kind
};

struct MeshSlice {
    uint32_t idx_offset;
    uint32_t idx_count;
    uint32_t vert_offset;
    uint32_t vert_count;
};

static inline simd::float4x4 make_look_at(simd::float3 eye, simd::float3 target, simd::float3 up,
                                          simd::float3& out_r, simd::float3& out_u, simd::float3& out_f) {
    out_f = simd::normalize(target - eye);
    out_r = simd::normalize(simd::cross(out_f, up));
    out_u = simd::cross(out_r, out_f);
    simd::float4x4 m = matrix_identity_float4x4;
    m.columns[0] = simd::make_float4(out_r.x, out_u.x, -out_f.x, 0.0f);
    m.columns[1] = simd::make_float4(out_r.y, out_u.y, -out_f.y, 0.0f);
    m.columns[2] = simd::make_float4(out_r.z, out_u.z, -out_f.z, 0.0f);
    m.columns[3] = simd::make_float4(-simd::dot(out_r, eye), -simd::dot(out_u, eye), simd::dot(out_f, eye), 1.0f);
    return m;
}

static inline simd::float4x4 make_persp(float fov_deg, float aspect, float zn, float zf) {
    float f = 1.0f / std::tan(fov_deg * 0.5f * 3.1415926535f / 180.0f);
    simd::float4x4 m = {};
    m.columns[0] = simd::make_float4(f / aspect, 0, 0, 0);
    m.columns[1] = simd::make_float4(0, f, 0, 0);
    m.columns[2] = simd::make_float4(0, 0, zf / (zn - zf), -1.0f);
    m.columns[3] = simd::make_float4(0, 0, (zn * zf) / (zn - zf), 0);
    return m;
}

static inline simd::float4x4 make_ortho(float l, float r, float b, float t, float zn, float zf) {
    simd::float4x4 m = {};
    m.columns[0] = simd::make_float4(2.0f / (r - l), 0, 0, 0);
    m.columns[1] = simd::make_float4(0, 2.0f / (t - b), 0, 0);
    m.columns[2] = simd::make_float4(0, 0, 1.0f / (zn - zf), 0);
    m.columns[3] = simd::make_float4(-(r + l) / (r - l), -(t + b) / (t - b), zn / (zn - zf), 1.0f);
    return m;
}

struct Frustum {
    simd::float4 planes[6];
};

static inline Frustum extract_frustum(const simd::float4x4& vp) {
    auto row = [&](int i) {
        return simd::make_float4(vp.columns[0][i], vp.columns[1][i], vp.columns[2][i], vp.columns[3][i]);
    };
    auto norm = [](simd::float4 p) {
        float l = simd::length(simd::make_float3(p.x, p.y, p.z));
        return (l > 1e-6f) ? (p / l) : p;
    };
    simd::float4 r0 = row(0), r1 = row(1), r2 = row(2), r3 = row(3);
    Frustum fr;
    fr.planes[0] = norm(r3 + r0); // left
    fr.planes[1] = norm(r3 - r0); // right
    fr.planes[2] = norm(r3 + r1); // bottom
    fr.planes[3] = norm(r3 - r1); // top
    fr.planes[4] = norm(r2);      // near (Metal 0..1)
    fr.planes[5] = norm(r3 - r2); // far
    return fr;
}

static inline bool sphere_in_frustum(const Frustum& fr, simd::float3 c, float r) {
    for (int i = 0; i < 6; ++i) {
        if (simd::dot(simd::make_float3(fr.planes[i].x, fr.planes[i].y, fr.planes[i].z), c) + fr.planes[i].w < -r)
            return false;
    }
    return true;
}

// CPU mirror of GPU wind function (for deterministic root_lock == 0.0 & crown sway proof)
static inline simd::float3 eval_wind_cpu(simd::float3 lp, simd::float4 c0, simd::float3 wp, float seed01, float t) {
    float sway_w = c0.x;
    if (sway_w <= 1e-5f) return simd::make_float3(0.0f, 0.0f, 0.0f);
    float ph = seed01 * 6.283185f + wp.x * 0.14f + wp.z * 0.11f;
    float gust = 0.65f + 0.35f * std::sin(t * 0.95f + ph * 0.5f);
    float primary = std::sin(t * 1.45f + ph) * 0.16f * gust * sway_w;
    float lateral = std::cos(t * 1.12f + ph * 1.3f) * 0.07f * gust * sway_w;
    float flutter = std::sin(t * 5.6f + ph * 3.1f + c0.z * 12.0f + lp.x * 1.7f) * 0.045f * c0.y;
    return simd::make_float3(primary * 0.85f + lateral * 0.45f + flutter,
                             flutter * 0.35f - std::abs(primary) * 0.12f,
                             primary * 0.52f - lateral * 0.72f + flutter * 0.6f);
}

static inline double percentile_ms(std::vector<double> v, double p) {
    if (v.empty()) return 0.0;
    std::sort(v.begin(), v.end());
    double idx = (p / 100.0) * (double)(v.size() - 1);
    size_t lo = (size_t)std::floor(idx), hi = std::min(lo + 1, v.size() - 1);
    return v[lo] + (v[hi] - v[lo]) * (idx - (double)lo);
}

static inline double mean_ms(const std::vector<double>& v) {
    if (v.empty()) return 0.0;
    double s = 0.0; for (double x : v) s += x; return s / (double)v.size();
}

struct ForestMetrics {
    const char* gpu_name;
    double bake_bark_ms, bake_floor_ms, bake_leaf_ms, bake_prop_mats_ms;
    std::vector<double> shadow_ms, ground_ms, grass_ms, props_ms, trunk_ms, canopy_ms, total_ms;
    uint32_t total_trees, visible_trees, lod0_count, lod1_count, lod2_count;
    uint32_t visible_grass_blades, total_props, visible_props, loose_leaves_count;
    uint32_t visible_trunk_tris, visible_canopy_tris, visible_grass_tris, visible_props_tris, visible_leaves_tris;
    uint32_t instanced_draw_calls;
    uint64_t vram_bark_bytes, vram_floor_bytes, vram_leaf_bytes, vram_prop_mats_bytes, vram_mesh_bytes, vram_understory_bytes;
    float wind_root_disp_m, wind_crown_disp_m, wind_pixel_diff_pct;
};

static inline void write_forest_metrics_json(const std::string& path, const ForestMetrics& m) {
    double tot_avg = mean_ms(m.total_ms);
    double can_avg = mean_ms(m.canopy_ms);
    double overdraw_pct = (tot_avg > 1e-6) ? (100.0 * can_avg / tot_avg) : 0.0;
    uint64_t vram_tot = m.vram_bark_bytes + m.vram_floor_bytes + m.vram_leaf_bytes
                      + m.vram_prop_mats_bytes + m.vram_mesh_bytes + m.vram_understory_bytes;
    double vram_mb = (double)vram_tot / (1024.0 * 1024.0);
    uint32_t tot_tris = m.visible_trunk_tris + m.visible_canopy_tris + m.visible_grass_tris
                      + m.visible_props_tris + m.visible_leaves_tris;
    std::ofstream(path) << std::fixed << std::setprecision(4)
        << "{\n"
        << "  \"gpu_device\": \"" << m.gpu_name << "\",\n"
        << "  \"resolution\": \"1920x1080\",\n"
        << "  \"bake_bark_2048_ms\": " << m.bake_bark_ms << ",\n"
        << "  \"bake_floor_2048_ms\": " << m.bake_floor_ms << ",\n"
        << "  \"bake_leaf_1024_ms\": " << m.bake_leaf_ms << ",\n"
        << "  \"bake_prop_mats_512_ms\": " << m.bake_prop_mats_ms << ",\n"
        << "  \"shadow_avg_ms\": " << mean_ms(m.shadow_ms) << ", \"shadow_p95_ms\": " << percentile_ms(m.shadow_ms, 95.0) << ",\n"
        << "  \"ground_avg_ms\": " << mean_ms(m.ground_ms) << ", \"ground_p95_ms\": " << percentile_ms(m.ground_ms, 95.0) << ",\n"
        << "  \"grass_avg_ms\": "  << mean_ms(m.grass_ms)  << ", \"grass_p95_ms\": "  << percentile_ms(m.grass_ms, 95.0)  << ",\n"
        << "  \"props_avg_ms\": "  << mean_ms(m.props_ms)  << ", \"props_p95_ms\": "  << percentile_ms(m.props_ms, 95.0)  << ",\n"
        << "  \"trunk_avg_ms\": "  << mean_ms(m.trunk_ms)  << ", \"trunk_p95_ms\": "  << percentile_ms(m.trunk_ms, 95.0)  << ",\n"
        << "  \"canopy_avg_ms\": " << can_avg              << ", \"canopy_p95_ms\": " << percentile_ms(m.canopy_ms, 95.0) << ",\n"
        << "  \"canopy_overdraw_share_pct\": " << overdraw_pct << ",\n"
        << "  \"total_avg_ms\": "  << tot_avg              << ", \"total_p95_ms\": "  << percentile_ms(m.total_ms, 95.0)  << ",\n"
        << "  \"total_trees\": "   << m.total_trees        << ", \"visible_trees\": " << m.visible_trees << ",\n"
        << "  \"lod0_trees\": "    << m.lod0_count         << ", \"lod1_trees\": "    << m.lod1_count << ", \"lod2_trees\": " << m.lod2_count << ",\n"
        << "  \"visible_grass_blades\": " << m.visible_grass_blades << ",\n"
        << "  \"total_props\": "   << m.total_props        << ", \"visible_props\": " << m.visible_props << ",\n"
        << "  \"loose_leaves_count\": " << m.loose_leaves_count << ",\n"
        << "  \"visible_trunk_tris\": "  << m.visible_trunk_tris  << ", \"visible_canopy_tris\": " << m.visible_canopy_tris << ",\n"
        << "  \"visible_grass_tris\": "  << m.visible_grass_tris  << ", \"visible_props_tris\": "  << m.visible_props_tris  << ",\n"
        << "  \"visible_leaves_tris\": " << m.visible_leaves_tris << ", \"visible_total_tris\": "  << tot_tris << ",\n"
        << "  \"instanced_draw_calls\": " << m.instanced_draw_calls << ",\n"
        << "  \"vram_bark_mb\": "       << (double)m.vram_bark_bytes       / (1024.0 * 1024.0) << ",\n"
        << "  \"vram_floor_mb\": "      << (double)m.vram_floor_bytes      / (1024.0 * 1024.0) << ",\n"
        << "  \"vram_leaf_mb\": "       << (double)m.vram_leaf_bytes       / (1024.0 * 1024.0) << ",\n"
        << "  \"vram_prop_mats_mb\": "  << (double)m.vram_prop_mats_bytes  / (1024.0 * 1024.0) << ",\n"
        << "  \"vram_mesh_mb\": "       << (double)m.vram_mesh_bytes       / (1024.0 * 1024.0) << ",\n"
        << "  \"vram_understory_mb\": " << (double)m.vram_understory_bytes / (1024.0 * 1024.0) << ",\n"
        << "  \"vram_total_mb\": "      << vram_mb << ",\n"
        << "  \"wind_root_lock_disp_m\": " << m.wind_root_disp_m << ",\n"
        << "  \"wind_crown_sway_disp_m\": " << m.wind_crown_disp_m << ",\n"
        << "  \"wind_frame_diff_pct\": " << m.wind_pixel_diff_pct << "\n"
        << "}\n";
}

struct ForestRng {
    uint32_t s;
    explicit ForestRng(uint32_t seed) : s(seed ? seed : 1u) {}
    uint32_t next_u() {
        s = s * 1664525u + 1013904223u;
        uint32_t w = ((s >> ((s >> 28u) + 4u)) ^ s) * 277803737u;
        return (w >> 22u) ^ w;
    }
    float next_f() { return float(next_u() & 0x00FFFFFFu) * (1.0f / 16777216.0f); }
    float range(float a, float b) { return a + (b - a) * next_f(); }
};

static inline std::vector<TreeInstance> generate_forest_instances(uint32_t seed) {
    ForestRng rng(seed + 777u);
    std::vector<TreeInstance> out;
    out.reserve(kMaxTrees);

    auto add_tree = [&](float x, float z, uint32_t sp, float sc, float yaw, float lean) {
        float y = forest_terrain_y(x, z);
        TreeInstance t = {};
        t.pos_scale        = simd::make_float4(x, y, z, sc);
        t.yaw_lean_seed_sp = simd::make_float4(yaw, lean, rng.next_f(), (float)sp);
        float h_shift = rng.range(-0.10f, 0.12f);
        float v_shift = rng.range(0.80f, 1.14f);
        // Cool darker blue-green conifer tint vs natural olive-oak variation
        if (sp == 2u) t.tint_lod = simd::make_float4(v_shift * 0.68f, v_shift * 0.92f, v_shift * 1.08f, 1.0f);
        else          t.tint_lod = simd::make_float4(v_shift * (1.0f + h_shift), v_shift, v_shift * (1.0f - h_shift * 0.7f), 1.0f);
        float base_h = (sp == 2u) ? 16.0f : 12.6f;
        float base_r = (sp == 2u) ? 4.4f  : 5.8f;
        t.meta = simd::make_float4(base_h * sc, base_r * sc, 0.0f, 0.0f);
        out.push_back(t);
    };

    // Hero foreground composition (framing sunlit mossy glade + closeup subject + dense closed horizon)
    add_tree(-2.45f, -5.35f, 0u, 1.08f, 0.42f, 0.025f);  // Hero Oak #0 (closeup + interior left)
    add_tree( 3.85f, -8.80f, 1u, 1.08f, 2.15f, -0.02f);  // Hero Oak #1 (interior right)
    add_tree(-5.00f, -13.5f, 2u, 1.06f, 0.85f, 0.01f);   // True Conifer Pine left-mid
    add_tree( 5.20f, -15.4f, 2u, 1.12f, 1.90f, -0.01f);  // True Conifer Pine right-mid
    add_tree(-7.40f,  2.20f, 0u, 1.12f, 1.20f, 0.02f);   // Overhead canopy shadow caster left (opens golden glade sunbeam!)
    add_tree( 7.60f,  1.20f, 1u, 1.10f, 3.80f, -0.02f);  // Overhead canopy shadow caster right
    // Dense multi-layered background forest wall closing the horizon completely (ZERO bare gap!)
    const float wall[][4] = {
        {-0.9f,-20.5f,0,1.15f}, { 2.1f,-22.5f,2,1.18f}, {-3.4f,-24.5f,1,1.14f}, { 0.4f,-26.0f,0,1.20f},
        {-6.8f,-21.5f,2,1.15f}, { 6.5f,-22.0f,0,1.16f}, {-1.8f,-29.5f,2,1.22f}, { 3.2f,-30.5f,1,1.18f},
        {-5.2f,-32.0f,0,1.20f}, { 0.8f,-34.5f,2,1.24f}, {-8.5f,-28.0f,1,1.18f}, { 8.4f,-27.5f,2,1.20f},
        {-11.5f,-20.0f,0,1.14f},{ 11.2f,-19.5f,2,1.16f},{-13.0f,-26.5f,2,1.20f},{ 12.8f,-25.5f,0,1.18f}
    };
    for (auto& w : wall) add_tree(w[0], w[1], (uint32_t)w[2], w[3], rng.range(0.0f, 6.28f), rng.range(-0.03f, 0.03f));

    // Dense closed-canopy forest patch (~102m x 102m, ~286 canopy trees; understory via Biome Onda 3C)
    const int gx_n = 17, gz_n = 17;
    const float cell = 5.9f;
    for (int iz = 0; iz < gz_n && out.size() < 286; ++iz) {
        for (int ix = 0; ix < gx_n && out.size() < 286; ++ix) {
            float x = -49.5f + ((float)ix + rng.range(0.14f, 0.86f)) * cell;
            float z = -59.0f + ((float)iz + rng.range(0.14f, 0.86f)) * cell;
            float glade_x = x - 1.2f * std::sin(z * 0.08f);
            if (z > -18.0f && z < 6.0f && std::abs(glade_x) < 3.5f) continue;
            if (z > -5.5f && z < 5.0f && std::abs(x) < 4.5f) continue;
            bool too_close = false;
            for (size_t k = 0; k < std::min<size_t>(out.size(), 22); ++k) {
                float dx = x - out[k].pos_scale.x, dz = z - out[k].pos_scale.z;
                if (dx * dx + dz * dz < 8.5f) { too_close = true; break; }
            }
            if (too_close) continue;
            float r = rng.next_f();
            uint32_t sp = (r < 0.42f) ? 0u : ((r < 0.72f) ? 1u : 2u);
            float sc = rng.range(0.84f, 1.26f);
            add_tree(x, z, sp, sc, rng.range(0.0f, 6.283185f), rng.range(-0.045f, 0.045f));
        }
    }
    return out;
}

struct TreeBucketSpan { uint32_t offset, count; };

static inline void cull_and_bucket_trees(
    const std::vector<TreeInstance>& all_trees, const MeshSlice* trunk_slices, const MeshSlice* canopy_slices,
    simd::float3 eye, const simd::float4x4& vp, bool for_shadow,
    TreeInstance* dst, TreeBucketSpan* spans,
    uint32_t& out_vis, uint32_t& out_l0, uint32_t& out_l1, uint32_t& out_l2,
    uint32_t& out_t_tris, uint32_t& out_c_tris, uint32_t& out_dc
) {
    Frustum fr = extract_frustum(vp);
    std::vector<TreeInstance> buckets[kNumBuckets];
    uint32_t vis_cnt = 0, l0 = 0, l1 = 0, l2 = 0;
    for (const TreeInstance& src : all_trees) {
        simd::float3 p = simd::make_float3(src.pos_scale.x, src.pos_scale.y, src.pos_scale.z);
        float h = src.meta.x, cr = src.meta.y;
        simd::float3 ctr = p + simd::make_float3(0.0f, h * 0.48f, 0.0f);
        float bound_r = std::max(h * 0.58f, cr * 1.15f);
        if (!for_shadow && !sphere_in_frustum(fr, ctr, bound_r)) continue;
        float dist = simd::length(p - eye);
        if (for_shadow && dist > 58.0f) continue;
        uint32_t sp = (uint32_t)(src.yaw_lean_seed_sp.w + 0.5f);
        if (dist < 38.0f) {
            TreeInstance ti = src;
            ti.tint_lod.w = (dist > 35.0f) ? (1.0f - (dist - 35.0f) / 3.0f) : 1.0f;
            buckets[sp * kNumLods + 0].push_back(ti); ++l0;
        }
        if (dist >= 35.0f && dist < 68.0f) {
            TreeInstance ti = src;
            ti.tint_lod.w = (dist < 38.0f) ? -((dist - 35.0f) / 3.0f) : ((dist > 64.0f) ? (1.0f - (dist - 64.0f) / 4.0f) : 1.0f);
            buckets[sp * kNumLods + 1].push_back(ti); if (dist >= 38.0f) ++l1;
        }
        if (dist >= 64.0f) {
            TreeInstance ti = src;
            ti.tint_lod.w = (dist < 68.0f) ? -((dist - 64.0f) / 4.0f) : 1.0f;
            buckets[sp * kNumLods + 2].push_back(ti); if (dist >= 68.0f) ++l2;
        }
        ++vis_cnt;
    }
    uint32_t cursor = 0, t_tris = 0, c_tris = 0, d_calls = 0;
    for (uint32_t b = 0; b < kNumBuckets; ++b) {
        spans[b].offset = cursor; spans[b].count = (uint32_t)buckets[b].size();
        for (const TreeInstance& ti : buckets[b]) dst[cursor++] = ti;
        if (!for_shadow && spans[b].count > 0) {
            t_tris += (trunk_slices[b].idx_count / 3u) * spans[b].count;
            c_tris += (canopy_slices[b].idx_count / 3u) * spans[b].count;
            d_calls += 2u;
        }
    }
    if (!for_shadow) {
        out_vis = vis_cnt; out_l0 = l0; out_l1 = l1; out_l2 = l2;
        out_t_tris = t_tris; out_c_tris = c_tris; out_dc = d_calls;
    }
}

static inline ForestUniforms make_forest_uniforms(
    const std::vector<TreeInstance>& all_trees, simd::float3 eye, simd::float3 target,
    float fov, float wind_t, float fog_d, float shd_span,
    simd::float3 sun_dir_raw = simd::make_float3(0.46f, 0.54f, -0.70f),
    float sun_intensity = 22.5f, float exposure = 2.32f
) {
    simd::float3 r, u, f; float aspect = (float)kWidth / (float)kHeight;
    simd::float4x4 V = make_look_at(eye, target, simd::make_float3(0, 1, 0), r, u, f);
    simd::float4x4 P = make_persp(fov, aspect, 0.12f, 260.0f);
    simd::float4x4 VP = simd_mul(P, V);
    simd::float3 sun_d = simd::normalize(sun_dir_raw);
    simd::float3 shd_ctr = eye + f * (shd_span * 0.42f);
    shd_ctr.y = forest_terrain_y(shd_ctr.x, shd_ctr.z) + 3.5f;
    simd::float3 lr, lu, lf;
    simd::float4x4 LV = make_look_at(shd_ctr + sun_d * 38.0f, shd_ctr, simd::make_float3(0, 1, 0), lr, lu, lf);
    simd::float4x4 LP = make_ortho(-shd_span, shd_span, -shd_span, shd_span, 2.0f, 95.0f);
    ForestUniforms fu = {};
    fu.view_proj = VP; fu.light_view_proj = simd_mul(LP, LV);
    fu.camera_pos_exp   = simd::make_float4(eye.x, eye.y, eye.z, exposure);
    fu.camera_fwd_time  = simd::make_float4(f.x, f.y, f.z, wind_t);
    fu.light_dir_sun    = simd::make_float4(sun_d.x, sun_d.y, sun_d.z, sun_intensity);
    fu.light_col_amb    = simd::make_float4(1.00f, 0.80f, 0.46f, 0.78f);
    fu.sky_right_aspect = simd::make_float4(r.x, r.y, r.z, aspect);
    fu.sky_up_tanfov    = simd::make_float4(u.x, u.y, u.z, std::tan(fov * 0.5f * 3.14159265f / 180.0f));
    fu.wind_fog_cfg     = simd::make_float4(0.85f, 0.52f, 1.0f, fog_d);
    fu.terrain_cfg      = simd::make_float4(kForestSpanM, kForestSpanM * 0.5f, 3.60f, 1.85f);
    for (int k = 0; k < 4; ++k)
        fu.hero_root_pos[k] = simd::make_float4(all_trees[k].pos_scale.x, all_trees[k].pos_scale.y, all_trees[k].pos_scale.z, 1.65f * all_trees[k].pos_scale.w);
    return fu;
}
