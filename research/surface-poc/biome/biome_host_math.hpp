// Bob Procedural Biome Generation — Camera, Matrix & Uniform Helpers for Metal Host
// Extracted from biome_host.mm to keep every module cleanly <= 450 LOC. MIT/Apache-2.0.
#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <simd/simd.h>
#include <vector>

static constexpr uint32_t kWidth = 1920, kHeight = 1080;
static constexpr uint32_t kClipSize = 2048, kShadowSize = 2048, kMeshRes = 224;
static constexpr uint32_t kGridW = 544, kGridH = 544, kMaxPerTier = 131072;
static constexpr uint32_t kPropGridW = 128, kPropGridH = 128, kMaxPerPropBucket = 1024;

struct ClipmapBakeParams {
    simd::float2 origin_xz; float span_m;
    uint32_t tex_size, seed; float wetness, puddle_level, _pad0;
};

struct GrassFrameUniforms {
    simd::float4x4 view_proj, light_view_proj;
    simd::float4 camera_pos_exp, camera_fwd_time, light_dir_sun, light_col_amb;
    simd::float4 clip_origin_span, near_origin_span, grid_origin_cell;
    simd::float4 sky_right_aspect, sky_up_tanfov;
    simd::uint4  grid_cfg;
    simd::float4 wind_fog_cfg;
    simd::float4 frustum_planes[4];
};

struct PropScatterConfig {
    simd::float4 grid_origin_cell;
    simd::uint4  prop_cfg;
};

struct DrawIndirectArgs { uint32_t vertexCount, instanceCount, vertexStart, baseInstance; };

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

static inline GrassFrameUniforms make_frame_uniforms(simd::float3 eye, simd::float3 target, float fov_deg,
                                                     float wind_t, uint32_t seed,
                                                     simd::float2 clip_orig, float clip_span,
                                                     simd::float2 near_orig, float near_span) {
    simd::float3 r, u, f;
    float aspect = (float)kWidth / (float)kHeight;
    simd::float4x4 V = make_look_at(eye, target, simd::make_float3(0, 1, 0), r, u, f);
    simd::float4x4 P = make_persp(fov_deg, aspect, 0.08f, 120.0f);
    simd::float4x4 VP = simd_mul(P, V);

    auto row = [&](int i) {
        return simd::make_float4(VP.columns[0][i], VP.columns[1][i], VP.columns[2][i], VP.columns[3][i]);
    };
    simd::float4 r0 = row(0), r1 = row(1), r3 = row(3);

    simd::float3 sun_d = simd::normalize(simd::make_float3(0.56f, 0.28f, -0.78f));
    simd::float3 shd_ctr = simd::make_float3(0.0f, 0.35f, -2.0f);
    simd::float3 lr, lu, lf;
    simd::float4x4 LV = make_look_at(shd_ctr + sun_d * 14.0f, shd_ctr, simd::make_float3(0, 1, 0), lr, lu, lf);
    simd::float4x4 LP = make_ortho(-6.2f, 6.2f, -6.2f, 6.2f, 1.0f, 30.0f);

    GrassFrameUniforms g = {};
    g.view_proj        = VP;
    g.light_view_proj  = simd_mul(LP, LV);
    g.camera_pos_exp   = simd::make_float4(eye.x, eye.y, eye.z, 1.34f);
    g.camera_fwd_time  = simd::make_float4(f.x, f.y, f.z, wind_t);
    g.light_dir_sun    = simd::make_float4(sun_d.x, sun_d.y, sun_d.z, 7.8f);
    g.light_col_amb    = simd::make_float4(1.00f, 0.70f, 0.36f, 0.44f);
    g.clip_origin_span = simd::make_float4(clip_orig.x, clip_orig.y, clip_span, 1.0f / clip_span);
    g.near_origin_span = simd::make_float4(near_orig.x, near_orig.y, near_span, 1.0f / near_span);
    float grid_span    = 15.0f;
    g.grid_origin_cell = simd::make_float4(eye.x - grid_span * 0.5f, eye.z - grid_span * 0.86f, grid_span / (float)kGridW, 16.5f);
    g.sky_right_aspect = simd::make_float4(r.x, r.y, r.z, aspect);
    g.sky_up_tanfov    = simd::make_float4(u.x, u.y, u.z, std::tan(fov_deg * 0.5f * 3.1415926535f / 180.0f));
    g.grid_cfg         = simd::make_uint4(kGridW, kGridH, kMaxPerTier, seed);
    g.wind_fog_cfg     = simd::make_float4(0.85f, 0.52f, 0.20f, 0.024f);
    g.frustum_planes[0] = norm_plane(r3 + r0);
    g.frustum_planes[1] = norm_plane(r3 - r0);
    g.frustum_planes[2] = norm_plane(r3 + r1);
    g.frustum_planes[3] = norm_plane(r3 - r1);
    return g;
}

static inline double percentile(std::vector<double> v, double p) {
    if (v.empty()) return 0.0;
    std::sort(v.begin(), v.end());
    double idx = (p / 100.0) * (double)(v.size() - 1);
    size_t lo = (size_t)std::floor(idx), hi = std::min(lo + 1, v.size() - 1);
    return v[lo] + (v[hi] - v[lo]) * (idx - (double)lo);
}
