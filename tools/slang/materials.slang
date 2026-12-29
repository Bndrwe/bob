// Bob material evaluator (matches src/render.rt, including POM, alpha_cutoff, double_sided).
module materials;

import shared;
import proc_layers;
import proc_plumage;
import shader_nodes;
import cc0_materials;

public static const uint SH_CHECKER = 1u;
public static const uint SH_NOISE = 2u;
public static const uint SH_MARBLE = 3u;
public static const uint SH_WOOD = 4u;
public static const uint SH_GRADIENT = 5u;
public static const uint SH_BRICK = 6u;
public static const uint SH_VORONOI = 7u;
public static const uint SH_WAVE = 8u;
public static const uint SH_STRIPES = 9u;
public static const uint SH_ALPINE = 10u;
public static const uint SH_WINDOWS = 11u;
public static const uint SH_RIPPLE = 12u;
public static const uint SH_PROC_GRANITE = 13u;
public static const uint SH_PROC_SOIL_GRAVEL = 14u;
public static const uint SH_PROC_GRANITE_MOSS = 15u;
public static const uint SH_PROC_MEADOW_TURF = 16u;
public static const uint SH_PROC_DIRT_ROAD = 17u;
public static const uint SH_PROC_DRY_CRATER = 18u;
public static const uint SH_PROC_ALPINE_SNOW_ROCK = 19u;
public static const uint SH_CC0_GRANITE = 20u;
public static const uint SH_CC0_WOOD = 21u;
public static const uint SH_CC0_BRICK = 22u;

public float mat_hash(int64_t x, int64_t y, int64_t z) {
    uint64_t h = (uint64_t(x) * 73856093ull) ^ (uint64_t(y) * 19349663ull) ^ (uint64_t(z) * 83492791ull);
    h = (h ^ (h >> 33u)) * 0xff51afd7ed558ccdull;
    h = (h ^ (h >> 33u)) * 0xc4ceb9fe1a85ec53ull;
    return float((h ^ (h >> 33u)) & 0xFFFFFFull) * (1.0f / 16777216.0f);
}

public float4 mat_noise(float3 p) {
    float3 cell = floor(p);
    float3 cc = clamp(cell, float3(-4.6e18f), float3(4.6e18f));
    int64_t cx = int64_t(cc.x), cy = int64_t(cc.y), cz = int64_t(cc.z);
    float3 t = p - cell;
    float3 f = t * t * (3.0f - 2.0f * t);
    float v000 = mat_hash(cx, cy, cz);
    float v100 = mat_hash(cx + 1, cy, cz);
    float v010 = mat_hash(cx, cy + 1, cz);
    float v110 = mat_hash(cx + 1, cy + 1, cz);
    float v001 = mat_hash(cx, cy, cz + 1);
    float v101 = mat_hash(cx + 1, cy, cz + 1);
    float v011 = mat_hash(cx, cy + 1, cz + 1);
    float v111 = mat_hash(cx + 1, cy + 1, cz + 1);
    float3 k = float3(v100, v010, v001) - v000;
    float xy = v110 - v010 - k.x;
    float yz = v011 - v001 - k.y;
    float zx = v101 - v001 - k.x;
    float xyz = v111 - v011 - v101 + v001 - xy;
    float value = v000 + dot(k, f) + xy * f.x * f.y + yz * f.y * f.z + zx * f.z * f.x + xyz * f.x * f.y * f.z;
    float3 grad = k + float3(xy * f.y + zx * f.z, xy * f.x + yz * f.z, yz * f.y + zx * f.x)
                    + xyz * f.yzx * f.zxy;
    return float4(6.0f * t * (1.0f - t) * grad, value);
}

public float4 mat_fbm(float3 q, uint octaves) {
    float4 result = float4(0.0f);
    float amplitude = 0.5f, frequency = 1.0f;
    for (uint i = 0u; i < octaves; ++i) {
        float4 noise = mat_noise(q);
        result.xyz += noise.xyz * (frequency * amplitude);
        result.w += noise.w * amplitude;
        q = q * 2.03f + float3(1.7f, 9.2f, 3.1f);
        amplitude *= 0.5f;
        frequency *= 2.03f;
    }
    return result / (1.0f - 2.0f * amplitude);
}

public float mat_voronoi(float3 p) {
    float3 cc = clamp(floor(p), float3(-4.6e18f), float3(4.6e18f));
    int64_t cx0 = int64_t(cc.x), cy0 = int64_t(cc.y), cz0 = int64_t(cc.z);
    float best2 = 1.0f;
    for (int x = -1; x <= 1; ++x) {
        for (int y = -1; y <= 1; ++y) {
            for (int z = -1; z <= 1; ++z) {
                int64_t cx = cx0 + int64_t(x), cy = cy0 + int64_t(y), cz = cz0 + int64_t(z);
                float3 d = (float3(float(cx), float(cy), float(cz)) - p) + float3(
                    mat_hash(cx, cy, cz),
                    mat_hash(cy, cz, cx + 7),
                    mat_hash(cz, cx, cy + 13));
                best2 = min(best2, dot(d, d));
            }
        }
    }
    return sqrt(best2);
}

public bool mat_mortar(float3 q) {
    float offset = frac(floor(q.z) * 0.5f);
    float2 tile = frac(q.xy * 0.5f + offset);
    return tile.x < 0.06f || frac(q.z) < 0.12f || (tile.y < 0.06f && abs(q.y) > 1e-9f);
}

public float mat_pattern(uint kind, float3 q, bool far = false) {
    switch (kind) {
        case SH_CHECKER: {
            float3 cell = floor(q);
            return 2.0f * frac(0.5f * (cell.x + cell.y + cell.z));
        }
        case SH_MARBLE: {
            float phase = q.x * 0.6f + q.z * 0.4f + 6.0f * mat_fbm(q * 0.8f, 6u).w;
            float v = 1.0f - abs(sin(phase));
            float v2 = v * v;
            return 0.85f * v2 * v2 * v2 + 0.15f * mat_fbm(q * 3.0f, 3u).w;
        }
        case SH_WOOD: {
            float f = 8.0f * (length(float2(q.y + 3.7f, q.z * 1.6f + 2.3f))
                + 0.8f * mat_fbm(q * float3(0.35f, 0.7f, 0.7f), 3u).w);
            float ring = frac(f);
            float late = ring * ring * ring * (1.0f - smoothstep(0.9f, 1.0f, ring))
                * (0.4f + 0.6f * mat_hash(int64_t(floor(f)), 5, 9));
            if (far) return 0.75f * late + 0.16f;
            float fibre = 0.6f * mat_noise(q * float3(0.8f, 24.0f, 24.0f)).w
                + 0.4f * mat_noise(q * float3(2.0f, 80.0f, 80.0f)).w;
            float pore = smoothstep(0.7f, 0.85f, mat_noise(q * float3(7.0f, 130.0f, 130.0f)).w);
            return saturate(0.75f * late + 0.55f * (fibre - 0.25f) + 0.3f * pore);
        }
        case SH_VORONOI: return mat_voronoi(q);
        case SH_WAVE: return 0.5f + 0.5f * sin(2.0f * (q.x + mat_fbm(q * 0.5f, 3u).w));
        case SH_STRIPES: return 2.0f * frac(floor(q.z) * 0.5f);
        default: return 0.0f;
    }
}

public float2 mat_planks(inout float3 p, float width, float fp) {
    bool glued = width < 0.0f;
    float w = abs(width), len = w * (glued ? 1e4f : 7.0f);
    float row = floor(p.y / w);
    float u = p.x / len + mat_hash(int64_t(row), 3, 11);
    float h = mat_hash(int64_t(floor(u)), int64_t(row), 5);
    float fy = (p.y / w - row) * w, fx = frac(u) * len;
    float edge = min(min(fy, w - fy), min(fx, len - fx));
    p += float3(h * 40.0f, frac(h * 7.0f) * 4.0f, h);
    float gap = 1.0f - smoothstep(0.0008f, 0.0009f + fp, edge);
    return glued ? float2(0.88f + 0.24f * h, 0.25f * gap) : float2(0.8f + 0.35f * h, gap);
}

public float mat_again(float x) { return frac(x * 61.0f); }

public void mat_brick(RawMat m, float3 q, float s, float v, float far,
                      out float3 base, out float3 lean) {
    float row = floor(q.z);
    float a = mat_hash(int64_t(floor((q.x + row) * 0.5f)), int64_t(floor((q.y + row) * 0.5f)), int64_t(row));
    float b = mat_again(a), near = 1.0f - far;
    float k = s >= 1.0f ? 0.5f + v : (b > 0.95f ? 0.7f : 0.86f + 0.24f * a);
    s = min(s + 0.12f * b, 1.0f);
    base = lerp(m.color.xyz, m.secondary.xyz, s * near + 0.2f * far) * (k * near + far);
    lean = float3(a - 0.5f, b - 0.5f, a - b) * (near * 0.05f);
}

public float mat_grime(float3 p, float up, float down, float3 n, float k) {
    float v = mat_noise(p * 0.4f).w - 0.5f, t = -0.6f * v;
    if (abs(n.z) < 0.5f) {
        float s = smoothstep(0.45f, 0.9f, mat_noise(p * float3(3.0f, 3.0f, 0.15f)).w);
        t += 0.55f * s * (0.25f + 1.0f / (1.0f + down * down)) + 0.4f * (1.0f - smoothstep(0.0f, 1.5f, up + 2.0f * v));
    }
    return 1.0f - k * t;
}

public bool mat_open(float2 o, float fl, float half_) {
    float up = o.y - fl;
    return abs(o.x * 2.0f - half_ - 0.5f) < 0.47f && up < 1.0f && up > (fl > 0.0f ? 0.3f : 0.05f);
}

public float2 mat_inside(float2 o, float2 e, float wide, float bay, float r) {
    bool up = e.y > 0.0f;
    float tu = ((e.x > 0.0f ? wide : 0.0f) - o.x) / e.x;
    float tv = ((up ? 0.96f : 0.1f) - o.y) / e.y;
    float t = min(min(tu, tv), 1.0f + 1.5f * r), shade = 0.45f + 0.35f * r;
    if (t == tv) {
        shade = up ? 0.75f : 0.2f;
        if (up && max(abs(frac((o.x + e.x * t) * bay * 2.0f) - 0.5f) * 3.0f, abs(frac(t * 1.6f) - 0.5f)) < 0.36f) shade = 5.0f;
    }
    float deep = 0.25f + 0.4f * mat_again(r);
    float k = mat_again(floor((o.x + e.x * deep) * bay * 5.0f) * 0.0137f + r);
    if (t > deep && o.y + e.y * deep < 0.13f + 0.25f * k * k) {
        t = deep;
        shade = 0.1f + 0.4f * mat_again(k);
    }
    return float2(min(shade, 1.0f) * 0.4f / (1.0f + 4.0f * t * t), shade * (0.4f + 0.8f * max(o.y + e.y * t, 0.0f)));
}

public float mat_windows(RawMat m, float3 p, float3 n, float3 d, float fp,
                         inout Mat o_mat, out float3 lean) {
    bool side = abs(n.x) > abs(n.y);
    float scale = m.secondary.w, bay = m.pattern.y > 0.0f ? m.pattern.y : 1.0f;
    float deep = max(-dot(d, n), 0.05f);
    float2 o = float2((side ? p.y : p.x) / bay, p.z + m.tex.w) * scale;
    float2 e = float2((side ? d.y : d.x) / bay, d.z) / deep + 1e-9f;
    float fl = floor(o.y), half_ = floor(o.x * 2.0f);
    bool hole = mat_open(o, fl, half_);
    o += e * 0.03f;
    float gl = hole && mat_open(o, fl, half_) ? 1.0f : 0.0f;
    float side_sign = (side ? n.x : n.y) < 0.0f ? -5.0f : 5.0f;
    int64_t f = int64_t(m.tex.x * 7.3f + m.tex.y * 3.1f + side_sign);
    float lit = m.emission.w > 0.0f ? m.emission.w : 0.5f;
    float all = mat_hash(int64_t(fl), f, 7);
    float wide = floor(1.0f + 5.0f * all), g = floor(o.x / wide);
    float on = mat_hash(int64_t(g), int64_t(fl), f), r = mat_again(on);
    float bright = on < lit || mat_again(all) < lit * 0.3f ? 0.2f + 0.8f * r * r : 0.0f;
    float h = mat_hash(int64_t(half_), int64_t(fl), f);
    float x = (h - 0.5f) * 0.016f + (o.x * 2.0f - half_ - 0.5f) * 0.006f;
    o -= float2(g * wide, fl);
    float2 seen = fl > 0.0f && 1.0f - o.y < 0.68f * r + 0.45f * h - 0.54f
        ? float2(0.45f, 0.35f) : mat_inside(o, e, wide, bay, r);
    float a = smoothstep(0.05f, 0.7f, fp);
    gl *= 1.0f - a;
    float light = bright * (seen.y * gl + 0.37f * a), c = seen.x * gl + 0.05f * a;
    gl += 0.64f * a;
    float t = 0.4f * mat_again(float(f) * 0.017f) + 0.5f * mat_again(r);
    o_mat.base = o_mat.base * ((1.0f - gl) * (hole ? 0.5f : 1.0f)) + m.secondary.xyz * (c * 5.0f);
    o_mat.emit = m.emission.xyz * float3(1.0f - 0.18f * t, 0.72f + 0.2f * t, 0.45f + 0.55f * t) * light;
    lean = float3(x, x, (mat_again(h) - 0.5f) * 0.016f) * gl;
    return gl;
}

public float4 mat_texel4(ImageInfo im, float2 uv, StructuredBuffer<float4> pixels) {
    uint2 size = uint2(im.width, im.height);
    uv.y *= float(im.width) / float(im.height);
    float2 xy = float2(frac(uv.x), 1.0f - frac(uv.y)) * float2(size);
    float2 pos = clamp(xy - 0.5f, float2(0.0f), max(float2(size) - 1.001f, float2(0.0f)));
    uint2 a = min(uint2(pos), size - 1u), b = min(a + 1u, size - 1u);
    float2 t = frac(pos);
    uint row0 = im.offset + a.y * im.width, row1 = im.offset + b.y * im.width;
    return lerp(lerp(pixels[row0 + a.x], pixels[row0 + b.x], t.x),
                lerp(pixels[row1 + a.x], pixels[row1 + b.x], t.x), t.y);
}

public float4 mat_photo4(ImageInfo im, StructuredBuffer<float4> pixels, float3 p,
                         float3 offset, float3 n, float scale) {
    if (im.width == 0u || im.height == 0u) return float4(0.0f, 0.0f, 0.0f, 1.0f);
    p = p / scale + offset / float(im.width);
    float3 weight = n * n;
    weight *= weight;
    float4 c = float4(0.0f);
    if (weight.x > 1e-3f) c += weight.x * mat_texel4(im, p.yz, pixels);
    if (weight.y > 1e-3f) c += weight.y * mat_texel4(im, p.xz, pixels);
    if (weight.z > 1e-3f) c += weight.z * mat_texel4(im, p.xy, pixels);
    return c / max(weight.x + weight.y + weight.z, 1e-12f);
}

public float3 mat_photo(ImageInfo im, StructuredBuffer<float4> pixels, float3 p,
                        float3 offset, float3 n, float scale) {
    return mat_photo4(im, pixels, p, offset, n, scale).xyz;
}

static Mat3 mat_turn_m() {
    Mat3 m;
    m.c0 = float3(0.0f, -0.8f, -0.6f);
    m.c1 = float3(0.8f, 0.36f, -0.48f);
    m.c2 = float3(0.6f, -0.48f, 0.64f);
    return m;
}

public void mat_finish(RawMat m, float3 p, float fp, inout Mat o_mat, inout float3 n) {
    Mat3 turn = mat_turn_m();
    float3 q = mat3_mul(turn, p) * m.thin.w;
    float4 noise = mat_fbm(q, 3u);
    float v = noise.w - 0.5f;
    float3 g = noise.xyz;
    if (m.grain.w == 2.0f) {
        o_mat.base *= 1.0f + 0.4f * v;
        o_mat.rough += (0.2f + o_mat.rough) * max(v, -0.1f);
        n = unit(n - mat3_tmul(turn, g) * 0.02f);
        return;
    }
    float tone = 1.0f + 0.5f * v;
    float k = m.thin.w * 40.0f;
    float near = saturate(1.5f - fp * k * 6.0f);
    float3 s = m.grain.xyz, t = cross(m.thin.xyz, s), up = cross(s, t);
    if (abs(dot(n, s)) > 0.7f) s = up;
    else if (abs(dot(n, t)) > 0.7f) t = up;
    float2 xy = float2(dot(p, s), dot(p, t)) * k, cell = floor(xy);
    float2 c = xy - cell - 0.5f;
    float id = cell.x;
    if (frac((cell.x + cell.y) * 0.5f) != 0.0f) {
        c = c.yx;
        id = cell.y + 0.5f;
        float3 sw = s; s = t; t = sw;
    }
    float cc = 1.0f - 4.0f * c.x * c.x, dd = 1.0f - 1.6f * c.y * c.y;
    g = mat3_tmul(turn, g) * 0.02f - (s * (4.0f * c.x * dd) + t * (1.6f * c.y * cc)) * near;
    tone += near * (0.5f * cc * dd - 0.3f + 0.3f * (mat_hash(int64_t(id * 2.0f), 1, 23) - 0.5f));
    o_mat.base *= tone;
    n = unit(n - (g - n * dot(g, n)));
}

static float3 look_tex(uint idx, float3 offset, bool laid, StructuredBuffer<ImageInfo> info,
                       StructuredBuffer<float4> pixels, Sheet sh, float3 pw, float3 n, float tile) {
    return laid ? mat_sheet(info[idx - 1u], pixels, sh, offset)
                : mat_photo(info[idx - 1u], pixels, pw, offset, n, tile);
}

public Mat eval_material(RawMat m, float3 pw, inout float3 n, float3 d, float fp,
                         StructuredBuffer<ImageInfo> info, StructuredBuffer<float4> pixels,
                         Sheet sheet, out PomInfo pom_out, float hit_ao = 1.0f) {
    Mat o_mat;
    o_mat.base = m.color.xyz;
    o_mat.emit = m.emission.xyz;
    o_mat.metallic = m.pbr.x;
    o_mat.rough = m.pbr.y;
    uint kind = uint(m.pattern.x);
    float bump = m.pattern.y, gloss = 0.0f;
    float3 local = pw - m.tex.xyz;
    float proc_alpha = 1.0f;
    bool proc_feather = (kind == SH_PLUMAGE || kind == SH_DOWN);
    bool is_cc0 = (kind >= SH_CC0_GRANITE && kind <= SH_CC0_BRICK);
    if (kind >= SH_PROC_GRANITE && kind <= SH_PROC_ALPINE_SNOW_ROCK) {
        Proc3DOut pr = eval_proc3d_layer(kind, local, n, d, m.pattern.z, m.secondary.w, m.pattern.y, fp);
        o_mat.base = pr.albedo * m.color.xyz;
        o_mat.rough = pr.roughness;
        n = pr.normal;
    } else if (is_cc0) {
        ShaderNodeOut pr = eval_cc0_material(kind, local, n, -d, fp, m.secondary.w, m.fx.y, m.edge.w, uint(max(m.pattern.z, 0.0f)));
        o_mat.base = pr.albedo * m.color.xyz * pr.ao;
        o_mat.rough = pr.roughness;
        o_mat.metallic = pr.metallic;
        n = pr.normal;
    } else if (kind == SH_PLUMAGE) {
        eval_plumage_3d(m, local, n, fp, sheet, o_mat);
    } else if (kind == SH_DOWN) {
        eval_down_3d(m, local, n, fp, hit_ao, o_mat, proc_alpha);
    } else if (kind != 0u) {
        float3 p = local;
        float scale = m.secondary.w;
        float2 board = float2(1.0f, 0.0f);
        bool along = kind == SH_WOOD || kind == SH_MARBLE;
        float3 ax = m.grain.xyz, ay = unit(cross(m.thin.xyz, ax)), az = cross(ax, ay);
        if (along) p = float3(dot(p, ax), dot(p, ay), dot(p, az));
        if (kind == SH_WOOD && m.pattern.z != 0.0f) {
            board = mat_planks(p, m.pattern.z, fp);
        }
        float3 q = p * scale + 1.234e-4f;
        float s, stone = 0.0f, far = 0.0f;
        float3 grad = float3(0.0f), lean = float3(0.0f);
        if (kind == SH_GRADIENT) {
            s = saturate(0.5f + 0.5f * p.z / max(m.tex.w, 1e-9f));
        } else if (kind == SH_NOISE || kind == SH_ALPINE) {
            float4 noise = mat_fbm(q, 5u);
            grad = noise.xyz;
            s = noise.w;
        } else if (kind == SH_RIPPLE) {
            s = 0.0f;
            if (bump > 0.0f) {
                float3 f = unit(float3(d.x, d.y + 1e-9f, 0.0f));
                float3 side = float3(-f.y, f.x, 0.0f);
                float3 g = mat_fbm(float3(dot(q, f), dot(q, side) * 0.25f, q.z), 4u).xyz;
                grad = (f * g.x + side * (g.y * 0.25f)) * abs(n.z);
            }
        } else if (kind == SH_BRICK) {
            q.z = (p.z * scale + 1.234e-4f) * 1.6f;
            q += 0.5f * select((abs(n) > float3(0.99999f)) && (frac(q) < float3(2.5e-4f)), float3(1.0f), float3(0.0f));
            float4 noise = mat_fbm(q * 3.0f, 3u);
            grad = noise.xyz * 0.45f;
            stone = 0.15f * noise.w;
            s = mat_mortar(q) ? 1.0f : stone;
        } else {
            s = mat_pattern(kind, q, fp * scale > 0.08f);
        }
        o_mat.base = lerp(m.color.xyz, m.secondary.xyz, s) * (board.x * (1.0f - 0.8f * board.y));
        o_mat.rough = lerp(o_mat.rough, 0.9f, board.y);
        if (kind == SH_ALPINE) {
            float line = m.pattern.z != 0.0f ? m.pattern.z : m.tex.z + m.tex.w * 0.35f;
            float rock = 1.0f - smoothstep(0.62f, 0.8f, n.z + (s - 0.5f) * 0.3f);
            float snow = smoothstep(-0.03f, 0.03f,
                (pw.z - line) / max(m.tex.w, 1e-9f) + (s - 0.5f) * 0.2f)
                * smoothstep(0.45f, 0.65f, n.z + (s - 0.5f) * 0.2f);
            float grain = mat_fbm(q * 5.0f, 3u).w;
            o_mat.base = lerp(lerp(m.color.xyz * (0.7f + 0.6f * s),
                                   m.secondary.xyz * (0.6f + 0.8f * grain), rock),
                              float3(0.9f, 0.92f, 0.96f), snow);
            o_mat.rough = 0.9f - 0.45f * snow;
        }
        if (m.emission.w > 0.0f) o_mat.emit *= s;
        float sm = scale / (kind == SH_BRICK ? 9.0f : (kind == SH_WINDOWS ? 0.3f : 4.0f));
        if (kind == SH_BRICK) {
            far = smoothstep(0.3f, 1.5f, fp * scale);
            mat_brick(m, q, s, stone * 3.0f, far, o_mat.base, lean);
        }
        if (m.pattern.z > 0.0f && (kind == SH_BRICK || kind == SH_WINDOWS || kind == SH_NOISE)) {
            o_mat.base *= mat_grime(pw * sm, (p.z + m.tex.w) * sm, (m.tex.w - p.z) * sm, n, m.pattern.z);
        }
        if (kind == SH_WINDOWS && abs(n.z) < 0.5f) {
            gloss = mat_windows(m, p, n, d, fp * scale, o_mat, lean);
            o_mat.metallic *= 1.0f - gloss;
            o_mat.rough = lerp(o_mat.rough, 0.03f, gloss);
        }
        if (any(lean != float3(0.0f))) n = unit(n + lean);
        if (kind == SH_MARBLE || kind == SH_WOOD) {
            o_mat.rough = clamp(o_mat.rough + (s - 0.5f) * 0.1f, 0.02f, 1.0f);
        }
        if (bump > 0.0f && kind != SH_WINDOWS && (kind != SH_WOOD || fp * scale < 0.2f)) {
            float safeScale = max(scale, 1e-3f);
            float e = 0.025f / safeScale;
            float3 g = float3(0.0f);
            if (kind == SH_NOISE || kind == SH_ALPINE || kind == SH_RIPPLE) {
                g = grad * scale;
            } else {
                for (uint axis = 0u; axis < 3u; ++axis) {
                    float3 sampleP = q;
                    sampleP[axis] += e * scale;
                    float value = kind == SH_BRICK
                        ? (mat_mortar(sampleP) ? 1.0f : stone + grad[axis] * e * scale)
                        : mat_pattern(kind, sampleP);
                    g[axis] = (value - s) / e;
                }
            }
            if (along) g = ax * g.x + ay * g.y + az * g.z;
            n = unit(n - (g - n * dot(g, n)) * ((1.0f - far) * bump * 0.02f / safeScale * scale));
        }
    }

    Mat3 turn = mat_turn_m();
    if (m.grain.w > 1.0f && fp * m.thin.w < 0.3f) mat_finish(m, local, fp, o_mat, n);
    if (m.fx.y > 0.0f && !is_cc0) {
        float wear = m.fx.y;
        float sm = mat_fbm(local * 25.0f + float3(3.1f, 7.7f, 1.3f), 4u).w;
        o_mat.base *= 1.0f - 0.12f * wear * sm;
        o_mat.rough += wear * 0.25f * smoothstep(0.4f, 0.8f, sm);
        float3 g = mat3_tmul(turn, mat_fbm(mat3_mul(turn, local) * 250.0f, 3u).xyz);
        n = unit(n - (g - n * dot(g, n)) * (wear * 0.02f * saturate(1.0f - fp * 500.0f)));
    }
    if (m.edge.w > 0.0f && !is_cc0) {
        float sm = mat_fbm(mat3_mul(turn, local) * 30.0f, 5u).w;
        o_mat.rough += m.edge.w * 0.3f * smoothstep(0.3f, 0.85f, sm);
    }

    float tile = m.pattern.w < 0.0f ? 1.0f : max(m.pattern.w, 1e-3f);
    bool laid = sheet.at.z > 0.0f;
    uint more = asuint(m.sssColor.w), coat = more & 0xffffu, tilt = more >> 16u;
    Sheet sh = sheet;
    pom_out = empty_pom();
    float pom = float(m.images.w >> 16u) * (0.25f / 65535.0f);
    if (pom > 0.0f && tilt > 0u && laid) {
        pom_out = pom_march(info[tilt - 1u], pixels, tilt, sheet, n, d, pom);
        if (pom_out.img > 0u) sh.at = pom_out.uv;
    }
    float tex_alpha = 1.0f;
    if (m.images.x > 0u) {
        float4 c4 = laid ? mat_sheet4(info[m.images.x - 1u], pixels, sh, float3(0.0f))
                         : mat_photo4(info[m.images.x - 1u], pixels, pw, float3(0.0f), n, tile);
        o_mat.base = c4.xyz * m.color.xyz;
        o_mat.emit *= c4.xyz;
        tex_alpha = saturate(c4.w);
    }
    if (m.images.y > 0u) {
        o_mat.rough = lum(look_tex(m.images.y, float3(0.0f), laid, info, pixels, sh, pw, n, tile));
    }
    o_mat.clearcoat = saturate(coat > 0u ? lum(look_tex(coat, float3(0.0f), laid, info, pixels, sh, pw, n, tile)) : m.finish.x);
    if (tilt > 0u || (m.images.z > 0u && bump != 0.0f)) {
        float3 t = sheet.u, b = sheet.v;
        if (!laid) onb(n, t, b);
        float3 c = look_tex(tilt > 0u ? tilt : m.images.z, float3(0.0f), laid, info, pixels, sh, pw, n, tile);
        if (tilt > 0u) {
            n = unit(n - (t * (0.5f - c.x) + b * (0.5f - c.y)) * ((bump > 0.0f ? bump : 1.0f) / max(c.z - 0.5f, 1e-3f)));
        } else {
            float h = lum(c);
            float dx = lum(look_tex(m.images.z, t, laid, info, pixels, sh, pw, n, tile)) - h;
            float dy = lum(look_tex(m.images.z, b, laid, info, pixels, sh, pw, n, tile)) - h;
            n = unit(n - (t * dx + b * dy) * bump);
        }
    }
    o_mat.metallic = saturate(o_mat.metallic);
    o_mat.rough = clamp(o_mat.rough, 0.02f, 1.0f);
    o_mat.transmission = saturate(m.pbr.z);
    o_mat.ior = max(m.pbr.w, 1.0001f);
    float r = (max(m.pbr.w, 1.0f) - 1.0f) / (max(m.pbr.w, 1.0f) + 1.0f);
    o_mat.f0 = max(min(1.186f * r * r, 0.04f), r * r) + gloss * 0.6f * lum(m.secondary.xyz);
    o_mat.sheen = proc_feather ? o_mat.sheen : saturate(m.finish.y);
    uint cutoff_u8 = (m.images.w >> 8u) & 255u;
    bool ds = (m.images.w & 4u) != 0u;
    o_mat.alpha = saturate(m.color.w) * ((cutoff_u8 > 0u || m.color.w < 1.0f) ? (tex_alpha * proc_alpha) : 1.0f);
    o_mat.cc_a = 0.0025f;
    o_mat.edge = m.edge.xyz;
    o_mat.asp = proc_feather ? o_mat.asp : sqrt(1.0f - 0.9f * saturate(m.finish.z));
    uint brush = m.images.w & 3u;
    if (!proc_feather) {
        o_mat.bt = brush == 1u ? float3(local.x, local.y, 0.0f) :
                   (brush == 2u ? float3(-local.y, local.x, 0.0f) : float3(0.0f));
    }
    if (ds && cutoff_u8 > 0u && m.fx.w > 0.0f) {
        o_mat.sheen = -max(o_mat.sheen, clamp(m.fx.w * 0.45f, 0.08f, 0.22f));
        if (brush == 0u && laid) o_mat.bt = sheet.v;
    }
    o_mat.lam = false;
    return o_mat;
}
