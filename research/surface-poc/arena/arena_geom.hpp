#pragma once
// =============================================================================
// Aethera Procedural Material Surface Research — Worker F
// Shared ABI Structs, Column-Major Math, and 5 Procedural Arena Geometries
// =============================================================================

#import <simd/simd.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <string>
#include <vector>

static constexpr uint32_t kWidth         = 1920;
static constexpr uint32_t kHeight        = 1080;
static constexpr uint32_t kShadowSize    = 2048;
static constexpr uint32_t kCacheTexSize  = 2048;
static constexpr uint32_t kCacheMipCount = 11; // 2048..2
static constexpr float    kCacheTileM    = 0.90f;
static constexpr uint32_t kSeed          = 42u;
static constexpr float    kBudget120FpsMs = 8.3333f;

struct ArenaUniforms {
    simd::float4x4 view_proj;
    simd::float4x4 light_view_proj;
    simd::float4x4 model;
    simd::float4   camera_pos;
    simd::float4   light_dir;
    simd::float4   light_color;
    simd::uint4    config;   // x=mat, y=tech, z=clay, w=seed
    simd::uint4    flags;    // x=telemetry, y=use_shadow, z=backdrop, w=pad
    simd::float4   disp_cfg; // x=disp_scale, y=cache_tile_m, z=0, w=0
};

struct VertexIn {
    simd::float4 pos_u;
    simd::float4 norm_v;
    simd::float4 tang_sign;
};

struct DisplacedVertex {
    simd::float4 pos_u;
    simd::float4 norm_v;
    simd::float4 tang_sign;
    simd::float4 base_pos_h;
};

struct HeightCacheDesc {
    uint32_t     base_size;
    uint32_t     mip_count;
    uint32_t     mip_offsets[12];
    simd::float2 uv_origin;
    simd::float2 uv_extent;
};

struct BakeParams {
    uint32_t material_id;
    uint32_t seed;
    uint32_t tex_size;
    uint32_t _pad0;
    float    tile_m;
    float    h_min;
    float    inv_span;
    float    _pad1;
};

struct DisplaceParams {
    uint32_t vertex_count;
    uint32_t material_id;
    uint32_t seed;
    uint32_t use_cache_tex;
    float    disp_scale;
    float    tile_m;
    float    h_min;
    float    h_span;
};

static inline simd::float3 f3(float x, float y, float z) {
    return simd::make_float3(x, y, z);
}

static inline simd::float3 lerp3(simd::float3 a, simd::float3 b, float t) {
    return a + (b - a) * t;
}

static inline simd::float4x4 mat_identity() { return matrix_identity_float4x4; }

static inline simd::float4x4 mat_translate(simd::float3 t) {
    simd::float4x4 m = matrix_identity_float4x4;
    m.columns[3] = simd::make_float4(t.x, t.y, t.z, 1.0f);
    return m;
}

static inline simd::float4x4 mat_scale(simd::float3 s) {
    simd::float4x4 m = matrix_identity_float4x4;
    m.columns[0].x = s.x; m.columns[1].y = s.y; m.columns[2].z = s.z;
    return m;
}

static inline simd::float4x4 mat_rotate_y(float rad) {
    float c = std::cos(rad), s = std::sin(rad);
    simd::float4x4 m = matrix_identity_float4x4;
    m.columns[0] = simd::make_float4( c, 0, -s, 0);
    m.columns[2] = simd::make_float4( s, 0,  c, 0);
    return m;
}

static inline simd::float4x4 mat_rotate_x(float rad) {
    float c = std::cos(rad), s = std::sin(rad);
    simd::float4x4 m = matrix_identity_float4x4;
    m.columns[1] = simd::make_float4(0,  c, s, 0);
    m.columns[2] = simd::make_float4(0, -s, c, 0);
    return m;
}

static inline simd::float4x4 mat_look_at(simd::float3 eye, simd::float3 target, simd::float3 up) {
    simd::float3 f = simd::normalize(target - eye);
    simd::float3 r = simd::normalize(simd::cross(f, up));
    simd::float3 u = simd::cross(r, f);
    simd::float4x4 m = matrix_identity_float4x4;
    m.columns[0] = simd::make_float4(r.x, u.x, -f.x, 0.0f);
    m.columns[1] = simd::make_float4(r.y, u.y, -f.y, 0.0f);
    m.columns[2] = simd::make_float4(r.z, u.z, -f.z, 0.0f);
    m.columns[3] = simd::make_float4(-simd::dot(r, eye), -simd::dot(u, eye), simd::dot(f, eye), 1.0f);
    return m;
}

static inline simd::float4x4 mat_perspective(float fov_y_deg, float aspect, float zn, float zf) {
    float f = 1.0f / std::tan(fov_y_deg * 0.5f * (float)M_PI / 180.0f);
    simd::float4x4 m = {};
    m.columns[0] = simd::make_float4(f / aspect, 0, 0, 0);
    m.columns[1] = simd::make_float4(0, f, 0, 0);
    m.columns[2] = simd::make_float4(0, 0, zf / (zn - zf), -1.0f);
    m.columns[3] = simd::make_float4(0, 0, (zn * zf) / (zn - zf), 0);
    return m;
}

static inline simd::float4x4 mat_ortho(float l, float r, float b, float t, float zn, float zf) {
    simd::float4x4 m = {};
    m.columns[0] = simd::make_float4(2.0f / (r - l), 0, 0, 0);
    m.columns[1] = simd::make_float4(0, 2.0f / (t - b), 0, 0);
    m.columns[2] = simd::make_float4(0, 0, 1.0f / (zn - zf), 0);
    m.columns[3] = simd::make_float4(-(r + l) / (r - l), -(t + b) / (t - b), zn / (zn - zf), 1.0f);
    return m;
}

struct CpuMesh {
    std::vector<VertexIn> vertices;
    std::vector<uint32_t> indices;
    simd::float4x4 model = mat_identity();
};

static inline CpuMesh make_grid_plane(float width_m, float height_m, uint32_t nx, uint32_t ny, bool horizontal_xz) {
    CpuMesh m;
    m.vertices.reserve((nx + 1) * (ny + 1));
    m.indices.reserve(nx * ny * 6);
    for (uint32_t iy = 0; iy <= ny; ++iy) {
        float fy = (float)iy / (float)ny;
        for (uint32_t ix = 0; ix <= nx; ++ix) {
            float fx = (float)ix / (float)nx;
            float px = (fx - 0.5f) * width_m;
            float py = (fy - 0.5f) * height_m;
            VertexIn v;
            if (horizontal_xz) {
                v.pos_u     = simd::make_float4(px, 0.0f, -py, fx * width_m);
                v.norm_v    = simd::make_float4(0.0f, 1.0f, 0.0f, fy * height_m);
                v.tang_sign = simd::make_float4(1.0f, 0.0f, 0.0f, 1.0f);
            } else {
                v.pos_u     = simd::make_float4(px, py, 0.0f, fx * width_m);
                v.norm_v    = simd::make_float4(0.0f, 0.0f, 1.0f, fy * height_m);
                v.tang_sign = simd::make_float4(1.0f, 0.0f, 0.0f, 1.0f);
            }
            m.vertices.push_back(v);
        }
    }
    for (uint32_t iy = 0; iy < ny; ++iy) {
        for (uint32_t ix = 0; ix < nx; ++ix) {
            uint32_t i0 = iy * (nx + 1) + ix, i1 = i0 + 1, i2 = i0 + (nx + 1), i3 = i2 + 1;
            m.indices.push_back(i0); m.indices.push_back(i1); m.indices.push_back(i3);
            m.indices.push_back(i0); m.indices.push_back(i3); m.indices.push_back(i2);
        }
    }
    return m;
}

static inline CpuMesh make_sphere(float radius_m, uint32_t seg_u, uint32_t seg_v) {
    CpuMesh m;
    m.vertices.reserve((seg_u + 1) * (seg_v + 1));
    m.indices.reserve(seg_u * seg_v * 6);
    float circ = 1.80f; // Exact 2x kCacheTileM (8 bricks around equator -> zero wrap seam!)
    float hemi = 0.90f; // Exact 1x kCacheTileM (12 courses pole-to-pole)
    for (uint32_t iv = 0; iv <= seg_v; ++iv) {
        float fv = (float)iv / (float)seg_v;
        float theta = fv * (float)M_PI;
        float st = std::sin(theta), ct = std::cos(theta);
        for (uint32_t iu = 0; iu <= seg_u; ++iu) {
            float fu = (float)iu / (float)seg_u;
            float phi = fu * 2.0f * (float)M_PI;
            float sp = std::sin(phi), cp = std::cos(phi);
            simd::float3 n = f3(st * cp, ct, st * sp);
            simd::float3 p = n * radius_m;
            simd::float3 t = f3(-sp, 0.0f, cp);
            if (simd::length(t) < 1e-4f) t = f3(1, 0, 0);
            VertexIn v;
            v.pos_u     = simd::make_float4(p.x, p.y, p.z, fu * circ);
            v.norm_v    = simd::make_float4(n.x, n.y, n.z, (1.0f - fv) * hemi);
            v.tang_sign = simd::make_float4(t.x, t.y, t.z, 1.0f);
            m.vertices.push_back(v);
        }
    }
    for (uint32_t iv = 0; iv < seg_v; ++iv) {
        for (uint32_t iu = 0; iu < seg_u; ++iu) {
            uint32_t i0 = iv * (seg_u + 1) + iu, i1 = i0 + 1, i2 = i0 + (seg_u + 1), i3 = i2 + 1;
            m.indices.push_back(i0); m.indices.push_back(i1); m.indices.push_back(i3);
            m.indices.push_back(i0); m.indices.push_back(i3); m.indices.push_back(i2);
        }
    }
    return m;
}

static inline CpuMesh make_beveled_cube(float size_m, float bevel_r_m, uint32_t subdiv) {
    CpuMesh m;
    float h = 0.5f * size_m;
    float inner = std::max(h - bevel_r_m, 1e-4f);
    struct FaceBasis { simd::float3 n, u, v; };
    FaceBasis faces[6] = {
        { { 0, 0, 1}, { 1, 0, 0}, { 0, 1, 0} }, { { 0, 0,-1}, {-1, 0, 0}, { 0, 1, 0} },
        { { 1, 0, 0}, { 0, 0,-1}, { 0, 1, 0} }, { {-1, 0, 0}, { 0, 0, 1}, { 0, 1, 0} },
        { { 0, 1, 0}, { 1, 0, 0}, { 0, 0,-1} }, { { 0,-1, 0}, { 1, 0, 0}, { 0, 0, 1} },
    };
    // Continuous perimeter U offsets around the 4 vertical faces (0, 0.45, 0.90, 1.35 m)
    // so brick courses & wood grain wrap seamlessly around beveled corners (G4 fix!).
    const float face_u_off[6] = { 0.00f, 0.90f, 0.45f, 1.35f, 0.00f, 0.00f };
    for (int f = 0; f < 6; ++f) {
        uint32_t base_idx = (uint32_t)m.vertices.size();
        for (uint32_t iy = 0; iy <= subdiv; ++iy) {
            float fy = (float)iy / (float)subdiv, sy = (fy * 2.0f - 1.0f) * h;
            for (uint32_t ix = 0; ix <= subdiv; ++ix) {
                float fx = (float)ix / (float)subdiv, sx = (fx * 2.0f - 1.0f) * h;
                simd::float3 p_box = faces[f].n * h + faces[f].u * sx + faces[f].v * sy;
                simd::float3 clamped = simd::clamp(p_box, f3(-inner, -inner, -inner), f3(inner, inner, inner));
                simd::float3 delta = p_box - clamped;
                float dlen = simd::length(delta);
                simd::float3 n_out = (dlen > 1e-6f) ? (delta / dlen) : faces[f].n;
                simd::float3 p_out = clamped + n_out * bevel_r_m;
                simd::float3 t_out = faces[f].u - simd::dot(faces[f].u, n_out) * n_out;
                if (simd::length(t_out) < 1e-4f) t_out = faces[f].v;
                t_out = simd::normalize(t_out);
                // Exact 0.45m UV span per cube face (2.0 bricks wide, 6.0 courses tall) with continuous wrap!
                float uv_span = 0.45f;
                VertexIn v;
                v.pos_u     = simd::make_float4(p_out.x, p_out.y, p_out.z, face_u_off[f] + fx * uv_span);
                v.norm_v    = simd::make_float4(n_out.x, n_out.y, n_out.z, fy * uv_span);
                v.tang_sign = simd::make_float4(t_out.x, t_out.y, t_out.z, 1.0f);
                m.vertices.push_back(v);
            }
        }
        for (uint32_t iy = 0; iy < subdiv; ++iy) {
            for (uint32_t ix = 0; ix < subdiv; ++ix) {
                uint32_t i0 = base_idx + iy * (subdiv + 1) + ix, i1 = i0 + 1, i2 = i0 + (subdiv + 1), i3 = i2 + 1;
                m.indices.push_back(i0); m.indices.push_back(i1); m.indices.push_back(i3);
                m.indices.push_back(i0); m.indices.push_back(i3); m.indices.push_back(i2);
            }
        }
    }
    return m;
}

static inline CpuMesh build_arena_floor() {
    auto g = make_grid_plane(2.80f, 2.80f, 4, 4, true);
    g.model = mat_translate(f3(0.0f, 0.0f, 0.20f));
    for (auto& v : g.vertices) {
        simd::float4 wp = simd_mul(g.model, simd::make_float4(v.pos_u.xyz, 1.0f));
        v.pos_u = simd::make_float4(wp.x, wp.y, wp.z, v.pos_u.w);
    }
    return g;
}

static inline CpuMesh build_arena_scene(int lod_tier) {
    // lod_tier: 0 = Base (A-D), 1 = Silhouette-Grade (F_v2), 2 = High-Res (E)
    uint32_t wall_nx = (lod_tier == 0) ? 4  : (lod_tier == 1 ? 80 : 160);
    uint32_t wall_ny = (lod_tier == 0) ? 4  : (lod_tier == 1 ? 48 : 96);
    uint32_t sph_u   = (lod_tier == 0) ? 48 : (lod_tier == 1 ? 112 : 160);
    uint32_t sph_v   = (lod_tier == 0) ? 24 : (lod_tier == 1 ? 56 : 80);
    uint32_t cube_n  = (lod_tier == 0) ? 12 : (lod_tier == 1 ? 40 : 64);
    uint32_t plane_n = (lod_tier == 0) ? 4  : (lod_tier == 1 ? 72 : 128);

    std::vector<CpuMesh> parts;
    { auto g = make_grid_plane(2.40f, 1.40f, wall_nx, wall_ny, false); g.model = mat_translate(f3(0.0f, 0.70f, -0.75f)); parts.push_back(std::move(g)); }
    { auto g = make_sphere(0.30f, sph_u, sph_v); g.model = mat_translate(f3(-0.64f, 0.30f, -0.05f)); parts.push_back(std::move(g)); }
    { auto g = make_beveled_cube(0.48f, 0.04f, cube_n); g.model = simd_mul(mat_translate(f3(0.58f, 0.24f, -0.02f)), mat_rotate_y(24.0f * (float)M_PI / 180.0f)); parts.push_back(std::move(g)); }
    { auto g = make_grid_plane(0.48f, 0.48f, plane_n, plane_n, false); g.model = simd_mul(mat_translate(f3(-0.02f, 0.23f, 0.48f)), mat_rotate_x(-25.0f * (float)M_PI / 180.0f)); parts.push_back(std::move(g)); }

    CpuMesh combined;
    for (auto& p : parts) {
        uint32_t base_v = (uint32_t)combined.vertices.size();
        simd::float3x3 m3 = simd::float3x3(p.model.columns[0].xyz, p.model.columns[1].xyz, p.model.columns[2].xyz);
        for (const auto& v : p.vertices) {
            simd::float4 wp = simd_mul(p.model, simd::make_float4(v.pos_u.xyz, 1.0f));
            simd::float3 wn = simd::normalize(simd_mul(m3, v.norm_v.xyz));
            simd::float3 wt = simd::normalize(simd_mul(m3, v.tang_sign.xyz));
            VertexIn outv;
            outv.pos_u     = simd::make_float4(wp.x, wp.y, wp.z, v.pos_u.w);
            outv.norm_v    = simd::make_float4(wn.x, wn.y, wn.z, v.norm_v.w);
            outv.tang_sign = simd::make_float4(wt.x, wt.y, wt.z, v.tang_sign.w);
            combined.vertices.push_back(outv);
        }
        for (uint32_t idx : p.indices) combined.indices.push_back(base_v + idx);
    }
    return combined;
}

struct CameraPreset { std::string name; simd::float3 eye; simd::float3 target; float fov_deg; };

struct PerfStats {
    double avg_ms = 0, p50_ms = 0, p95_ms = 0, p99_ms = 0, max_ms = 0, min_ms = 0;
    uint64_t rendered_pixels = 0;
    double actual_coverage_pct = 0, avg_field_evals_per_px = 0, avg_cache_lookups_per_px = 0, avg_pom_steps_per_px = 0;
    size_t vram_bytes = 0;
};

static inline double percentile(std::vector<double> v, double p) {
    if (v.empty()) return 0.0;
    std::sort(v.begin(), v.end());
    double idx = (p / 100.0) * (double)(v.size() - 1);
    size_t lo = (size_t)std::floor(idx), hi = (size_t)std::ceil(idx);
    return v[lo] * (1.0 - (idx - (double)lo)) + v[hi] * (idx - (double)lo);
}

static inline ArenaUniforms makeSkyUniforms(simd::float3 eye, simd::float3 target, float fov_deg, simd::float3 light_dir) {
    ArenaUniforms u = {};
    simd::float3 fwd = simd::normalize(target - eye);
    simd::float3 right = simd::normalize(simd::cross(fwd, f3(0, 1, 0)));
    simd::float3 up = simd::cross(right, fwd);
    u.model.columns[0] = simd::make_float4(right.x, up.x, fwd.x, 0.0f);
    u.model.columns[1] = simd::make_float4(right.y, up.y, fwd.y, 0.0f);
    u.model.columns[2] = simd::make_float4(right.z, up.z, fwd.z, 0.0f);
    u.model.columns[3] = simd::make_float4(0, 0, 0, 1);
    simd::float3 L = simd::normalize(light_dir);
    u.camera_pos = simd::make_float4(eye.x, eye.y, eye.z, 1.05f);
    u.light_dir  = simd::make_float4(L.x, L.y, L.z, 4.2f);
    u.disp_cfg   = simd::make_float4(0.0f, kCacheTileM, (float)kWidth / (float)kHeight, std::tan(fov_deg * 0.5f * (float)M_PI / 180.0f));
    return u;
}

static inline ArenaUniforms makeUniforms(simd::float3 eye, simd::float3 target, float fov_deg, simd::float3 light_dir,
                                         uint32_t mat_id, uint32_t tech_id, bool clay, bool tel, bool use_shadow,
                                         simd::float4x4 model_mat = mat_identity()) {
    ArenaUniforms u = {};
    u.view_proj = simd_mul(mat_perspective(fov_deg, (float)kWidth / (float)kHeight, 0.05f, 25.0f), mat_look_at(eye, target, f3(0, 1, 0)));
    simd::float3 L = simd::normalize(light_dir);
    u.light_view_proj = simd_mul(mat_ortho(-1.85f, 1.85f, -1.55f, 1.55f, 0.5f, 10.0f), mat_look_at(L * 4.5f, f3(0.0f, 0.35f, -0.05f), f3(0, 1, 0)));
    u.model       = model_mat;
    u.camera_pos  = simd::make_float4(eye.x, eye.y, eye.z, 1.05f);
    u.light_dir   = simd::make_float4(L.x, L.y, L.z, 4.2f);
    u.light_color = simd::make_float4(1.0f, 0.95f, 0.87f, 0.68f);
    u.config      = simd::make_uint4(mat_id, tech_id, clay ? 1u : 0u, kSeed);
    u.flags       = simd::make_uint4(tel ? 1u : 0u, use_shadow ? 1u : 0u, 0u, 0u);
    u.disp_cfg    = simd::make_float4((tech_id == 4u || tech_id == 5u) ? 1.0f : 0.0f, kCacheTileM, 0.0f, 0.0f);
    return u;
}
