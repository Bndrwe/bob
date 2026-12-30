// Bob Procedural Biome Generation — Camera, Matrix, Cascade & Interaction Helpers (W3B)
// Extracted from biome_host.mm to keep every module cleanly <= 450 LOC. MIT/Apache-2.0.
#pragma once

#include "biome_recipe.hpp"
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <iomanip>
#include <simd/simd.h>
#include <string>
#include <vector>

static constexpr uint32_t kWidth = 1920, kHeight = 1080;
static constexpr uint32_t kClipSize = 2048, kFarClipSize = 1024, kShadowSize = 2048, kPropMatSize = 512;
static constexpr uint32_t kMeshResNear = 160, kMeshResFar = 96;
static constexpr uint32_t kMaxPerTier = 131072;
static constexpr uint32_t kPropGridW = 144, kPropGridH = 144, kMaxPerPropBucket = 1536;
static constexpr uint32_t kLeafCount = 4096, kMaxImpulses = 16;

struct ClipmapBakeParams {
    simd::float2 origin_xz; float span_m;
    uint32_t tex_size, seed; float wetness, puddle_level; uint32_t stamp_count;
};

struct PropMatBakeParams { uint32_t tex_size, seed, mat_id, _pad0; };

struct GrassFrameUniforms {
    simd::float4x4 view_proj, light_view_proj;
    simd::float4 camera_pos_exp, camera_fwd_time, light_dir_sun, light_col_amb;
    simd::float4 clip_origin_span, near_origin_span, far_origin_span;
    simd::float4 player_pos_imp;
    simd::float4 sky_right_aspect, sky_up_tanfov;
    simd::uint4  grid_cfg;
    simd::float4 wind_fog_cfg;
    simd::float4 frustum_planes[4];
};

struct GrassCascadeParams {
    simd::int4   base_cell_dims;  // xy = snapped world cell origin, zw = grid_w, grid_h
    simd::float4 cell_dist_tier;  // x = cell_m, y = min_dist, z = max_dist, w = tier_id
};

struct PropScatterConfig {
    simd::float4 grid_origin_cell;
    simd::uint4  prop_cfg;
    simd::float4 dist_range;
};

struct LeafFrameUniforms {
    simd::float4x4 view_proj, light_view_proj;
    simd::float4 camera_pos_exp, camera_fwd_time, light_dir_sun, light_col_amb;
    simd::float4 clip_origin_span, far_origin_span, wind_fog_cfg;
    simd::float4 player_pos_dt;
    simd::uint4  leaf_cfg;
    simd::float4 frustum_planes[4];
};

struct DrawIndirectArgs { uint32_t vertexCount, instanceCount, vertexStart, baseInstance; };
struct GroundEntryParams { uint32_t mesh_res, is_far; };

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

static inline simd::float4 norm_plane(simd::float4 p) {
    float len = simd::length(simd::make_float3(p.x, p.y, p.z));
    return (len > 1e-6f) ? (p / len) : p;
}

static inline float approx_trail_x(float z) {
    return 0.65f * std::sin(z * 0.25f + 0.30f) + 0.26f * std::sin(z * 0.56f - 0.90f);
}

static inline GrassFrameUniforms make_frame_uniforms(
    simd::float3 eye, simd::float3 target, float fov_deg, float wind_t, uint32_t seed,
    const BiomeRecipe& recipe,
    simd::float2 clip_orig, float clip_span,
    simd::float2 near_orig, float near_span,
    simd::float2 far_orig,  float far_span,
    simd::float3 player_pos, uint32_t stamp_count, float fog_override = -1.0f
) {
    simd::float3 r, u, f;
    float aspect = (float)kWidth / (float)kHeight;
    simd::float4x4 V = make_look_at(eye, target, simd::make_float3(0, 1, 0), r, u, f);
    simd::float4x4 P = make_persp(fov_deg, aspect, 0.08f, 450.0f);
    simd::float4x4 VP = simd_mul(P, V);

    auto row = [&](int i) {
        return simd::make_float4(VP.columns[0][i], VP.columns[1][i], VP.columns[2][i], VP.columns[3][i]);
    };
    simd::float4 r0 = row(0), r1 = row(1), r3 = row(3);

    float snow_f = recipe.particle_col_snow.w;
    simd::float3 sun_d = simd::normalize(simd::make_float3(0.56f, 0.28f, -0.78f) * (1.0f - snow_f) +
                                         simd::make_float3(0.62f, 0.38f, -0.68f) * snow_f);
    simd::float3 shd_ctr = simd::make_float3(eye.x * 0.35f, eye.y * 0.25f, eye.z - 4.5f);
    simd::float3 lr, lu, lf;
    simd::float4x4 LV = make_look_at(shd_ctr + sun_d * 18.0f, shd_ctr, simd::make_float3(0, 1, 0), lr, lu, lf);
    simd::float4x4 LP = make_ortho(-9.0f, 9.0f, -9.0f, 9.0f, 1.0f, 42.0f);

    float fog_d = (fog_override >= 0.0f) ? fog_override : recipe.fog_col_density.w;
    float exp_v = 1.32f * (1.0f - snow_f) + 1.05f * snow_f;
    float amb_v = 0.44f * (1.0f - snow_f) + 0.56f * snow_f;

    GrassFrameUniforms g = {};
    g.view_proj        = VP;
    g.light_view_proj  = simd_mul(LP, LV);
    g.camera_pos_exp   = simd::make_float4(eye.x, eye.y, eye.z, exp_v);
    g.camera_fwd_time  = simd::make_float4(f.x, f.y, f.z, wind_t);
    g.light_dir_sun    = simd::make_float4(sun_d.x, sun_d.y, sun_d.z, recipe.sun_col_intensity.w);
    g.light_col_amb    = simd::make_float4(recipe.sun_col_intensity.x, recipe.sun_col_intensity.y, recipe.sun_col_intensity.z, amb_v);
    g.clip_origin_span = simd::make_float4(clip_orig.x, clip_orig.y, clip_span, 1.0f / clip_span);
    g.near_origin_span = simd::make_float4(near_orig.x, near_orig.y, near_span, 1.0f / near_span);
    g.far_origin_span  = simd::make_float4(far_orig.x, far_orig.y, far_span, 1.0f / far_span);
    g.player_pos_imp   = simd::make_float4(player_pos.x, player_pos.y, player_pos.z, (float)stamp_count);
    g.sky_right_aspect = simd::make_float4(r.x, r.y, r.z, aspect);
    g.sky_up_tanfov    = simd::make_float4(u.x, u.y, u.z, std::tan(fov_deg * 0.5f * 3.1415926535f / 180.0f));
    g.grid_cfg         = simd::make_uint4(0u, 0u, kMaxPerTier, seed);
    g.wind_fog_cfg     = simd::make_float4(0.85f, 0.52f, 0.24f, fog_d);
    g.frustum_planes[0] = norm_plane(r3 + r0);
    g.frustum_planes[1] = norm_plane(r3 - r0);
    g.frustum_planes[2] = norm_plane(r3 + r1);
    g.frustum_planes[3] = norm_plane(r3 - r1);
    return g;
}

static inline LeafFrameUniforms make_leaf_uniforms(const GrassFrameUniforms& g, simd::float3 player_pos, float dt, uint32_t imp_cnt, uint32_t seed) {
    LeafFrameUniforms l = {};
    l.view_proj = g.view_proj; l.light_view_proj = g.light_view_proj;
    l.camera_pos_exp = g.camera_pos_exp; l.camera_fwd_time = g.camera_fwd_time;
    l.light_dir_sun = g.light_dir_sun; l.light_col_amb = g.light_col_amb;
    l.clip_origin_span = g.clip_origin_span; l.far_origin_span = g.far_origin_span;
    l.wind_fog_cfg = g.wind_fog_cfg;
    l.player_pos_dt = simd::make_float4(player_pos.x, player_pos.y, player_pos.z, dt);
    l.leaf_cfg = simd::make_uint4(kLeafCount, imp_cnt, seed, 0u);
    for (int i = 0; i < 4; ++i) l.frustum_planes[i] = g.frustum_planes[i];
    return l;
}

// Builds world-snapped grass cascade parameters (Rule 1: integer cell anchoring, 0 swimming)
static inline GrassCascadeParams make_grass_cascade(simd::float3 eye, simd::float3 fwd, uint32_t gw, uint32_t gh,
                                                    float cell_m, float dmin, float dmax, uint32_t tier) {
    float span_x = (float)gw * cell_m, span_z = (float)gh * cell_m;
    simd::float2 f_xz = simd::make_float2(fwd.x, fwd.z);
    float flen = simd::length(f_xz);
    f_xz = (flen > 1e-4f) ? (f_xz / flen) : simd::make_float2(0.0f, -1.0f);
    simd::float2 center = simd::make_float2(eye.x, eye.z) + f_xz * (span_z * 0.42f);
    int32_t bx = (int32_t)std::floor((center.x - span_x * 0.5f) / cell_m);
    int32_t bz = (int32_t)std::floor((center.y - span_z * 0.5f) / cell_m);
    return { simd::make_int4(bx, bz, (int32_t)gw, (int32_t)gh), simd::make_float4(cell_m, dmin, dmax, (float)tier) };
}

// Populates biome_metrics.json with GPU timings, species counts, and active biome recipe name.

static inline double percentile(std::vector<double> v, double p) {
    if (v.empty()) return 0.0;
    std::sort(v.begin(), v.end());
    double idx = (p / 100.0) * (double)(v.size() - 1);
    size_t lo = (size_t)std::floor(idx), hi = std::min(lo + 1, v.size() - 1);
    return v[lo] + (v[hi] - v[lo]) * (idx - (double)lo);
}

static inline double mean_vec(const std::vector<double>& v) {
    if (v.empty()) return 0.0;
    double s = 0.0; for (double x : v) s += x; return s / (double)v.size();
}

// Finds nearest visible hero instance of a given archetype near desired_pos for deterministic close-up framing
static inline bool find_hero_prop(const simd::float4* prop_insts, const uint32_t* bucket_counts,
                                  uint32_t arch, simd::float3 desired_pos, simd::float3& out_pos, float& out_scale, float& out_yaw) {
    float best_d2 = 1e9f;
    bool found = false;
    for (uint32_t lod = 0; lod < 3u; ++lod) {
        uint32_t b = arch * 3u + lod;
        uint32_t cnt = std::min(bucket_counts[b], kMaxPerPropBucket);
        for (uint32_t k = 0; k < cnt; ++k) {
            simd::float4 ps = prop_insts[(b * kMaxPerPropBucket + k) * 4 + 0];
            simd::float4 gy = prop_insts[(b * kMaxPerPropBucket + k) * 4 + 1];
            simd::float3 p = simd::make_float3(ps.x, ps.y, ps.z);
            float d2 = simd::length_squared(p - desired_pos);
            if (d2 < best_d2) {
                best_d2 = d2; out_pos = p; out_scale = ps.w; out_yaw = gy.w; found = true;
            }
        }
    }
    return found;
}

struct BiomeBenchResult {
    const char* gpu_name;
    std::string biome_name;
    double bake_ms;
    std::vector<double> gnd, shd, gcs, gdrw, pcs, pdrw, lphys, tot;
    uint32_t blades_lod0, blades_lod1, blades_lod2, props_total, near_phys_props, vis_leaves;
    uint32_t props_by_arch[8];
};

static inline void write_biome_metrics_json(const std::string& path, const BiomeBenchResult& r) {
    std::ofstream(path) << std::fixed << std::setprecision(4)
        << "{\n"
        << "  \"gpu_device\": \"" << r.gpu_name << "\",\n"
        << "  \"biome\": \"" << r.biome_name << "\",\n"
        << "  \"resolution\": \"1920x1080\",\n"
        << "  \"clipmap_bake_ms\": " << r.bake_ms << ",\n"
        << "  \"ground_avg_ms\": " << mean_vec(r.gnd) << ", \"ground_p95_ms\": " << percentile(r.gnd, 95.0) << ",\n"
        << "  \"shadow_avg_ms\": " << mean_vec(r.shd) << ", \"shadow_p95_ms\": " << percentile(r.shd, 95.0) << ",\n"
        << "  \"grass_comp_avg_ms\": " << mean_vec(r.gcs) << ", \"grass_comp_p95_ms\": " << percentile(r.gcs, 95.0) << ",\n"
        << "  \"grass_draw_avg_ms\": " << mean_vec(r.gdrw) << ", \"grass_draw_p95_ms\": " << percentile(r.gdrw, 95.0) << ",\n"
        << "  \"props_comp_avg_ms\": " << mean_vec(r.pcs) << ", \"props_comp_p95_ms\": " << percentile(r.pcs, 95.0) << ",\n"
        << "  \"props_draw_avg_ms\": " << mean_vec(r.pdrw) << ", \"props_draw_p95_ms\": " << percentile(r.pdrw, 95.0) << ",\n"
        << "  \"leaves_phys_avg_ms\": " << mean_vec(r.lphys) << ", \"leaves_phys_p95_ms\": " << percentile(r.lphys, 95.0) << ",\n"
        << "  \"total_avg_ms\": " << mean_vec(r.tot) << ", \"total_p95_ms\": " << percentile(r.tot, 95.0) << ",\n"
        << "  \"blades_lod0\": " << r.blades_lod0 << ", \"blades_lod1\": " << r.blades_lod1 << ", \"blades_lod2\": " << r.blades_lod2 << ",\n"
        << "  \"visible_blades\": " << (r.blades_lod0 + r.blades_lod1 + r.blades_lod2) << ",\n"
        << "  \"props_total\": " << r.props_total << ", \"near_player_physics_props\": " << r.near_phys_props << ",\n"
        << "  \"props_by_species\": {\n"
        << "    \"fern\": " << r.props_by_arch[0] << ", \"clover\": " << r.props_by_arch[1]
        << ", \"mushroom\": " << r.props_by_arch[2] << ", \"wildflower\": " << r.props_by_arch[3] << ",\n"
        << "    \"twig\": " << r.props_by_arch[4] << ", \"pebble\": " << r.props_by_arch[5]
        << ", \"fallen_log\": " << r.props_by_arch[6] << ", \"boulder\": " << r.props_by_arch[7] << "\n"
        << "  },\n"
        << "  \"loose_leaves_total\": " << kLeafCount << ", \"loose_leaves_visible\": " << r.vis_leaves << "\n"
        << "}\n";
}
