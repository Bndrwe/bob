// Bob Metal. All scene buffers use arrays of 16-byte vectors shared with Rust.
#include <metal_stdlib>
#include <metal_raytracing>
using namespace metal;
using namespace raytracing;

constant float PI = M_PI_F;

struct RawMat {
    float4 color;       // xyz linear base, w alpha
    float4 secondary;   // xyz color2, w shader_scale
    float4 emission;    // xyz emissive * emission_strength, w lit
    float4 pbr;         // metallic, roughness, transmission, ior
    float4 finish;      // clearcoat, sheen, aniso, depth
    float4 pattern;     // sk as float, bump, snow, tscale
    float4 fx;          // round, wear, dirt, sss
    float4 edge;        // xyz edge tint, w rough_var
    float4 tex;         // xyz bbox centre, w half-height
    float4 sssRadius;   // w bitcast: where a bent part's corners before the bend are, past its first edge record
    float4 sssColor;    // w bitcast: 1-based clearcoat picture, and normal map times 65536 (0 = none)
    float4 grain;       // xyz direction the piece runs in, w finish (0 or 1 = none, 2 solid, 3 cloth)
    float4 thin;        // xyz its thinnest way across, w lumps of the finish to a unit of length
    uint4 images;       // xyz 1-based colour, roughness, bump (0 = none), w brush|ds<<2|cutoff<<8|pom16<<16
};

struct Sheet { float3 at, u, v; };
struct PomInfo { float3 uv, t, b, n; float h0, pom; uint img; };

struct Mat {
    float3 base;
    float metallic, rough, transmission, ior, clearcoat, sheen, f0;
    float3 emit;
    float alpha, cc_a;
    float3 edge;
    float asp;
    float3 bt;          // brushed rough direction before projection, zero for default
    bool lam;
#ifdef BOB_FUR  // the strands of fur, in ../../gpu/fur.h
    bool strand;
#endif
#ifdef BOB_AIR  // what falls, in ../../gpu/air.h
    bool flake;
#endif
};

struct Light {
    float4 pos;       // w type 0 point, 1 spot, 2 area, 3 sun
    float4 dir;       // w area width
    float4 tangent;   // w radius
    float4 bitangent; // w cos_max
    float4 color;     // w power
    float4 le;        // w camera
    float4 shape;     // cos_out, cos_in, area height, 1 a softbox, 2 a window
};

struct World {
    float4 top;       // w strength
    float4 horizon;   // w physical
    float4 bottom;    // w fog density
    float4 sun;       // xyz sun_dir, w sun_strength
    float4 glow;      // w glow_height
    float4 fog;       // xyz fog_color, w fog_height
    float4 hdri;      // x rotation radians; studio sweep: y and z middle, w radius (0 = none)
    float4 room;      // xyz the way to the window of a photo's studio, 0 = no room
    uint4 image;      // width (0 = no HDRI), height, pixel offset, pixel count
};

struct Config {
    float4 pos;     // w tan_half
    float4 forward; // w ortho_h (zero for perspective)
    float4 right;   // w aperture
    float4 up;      // w focus
    float4 params;  // ground z, clamp, pixel angle, emitter total
    uint4 frame;    // width, height, samples, bounces
    uint4 counts;   // ground material (0xffffffff = none), lights, emitters, triangles
    uint4 options;  // seed low, seed high, all opaque, transparent background
    World world;
};

struct ImageInfo { uint width, height, offset, length; }; // length with its smaller copies, which follow it
struct Emitter { uint tri; float cdf; float lum; float pad; };
// squares accumulates the squared lengths of the colour, albedo and normal. The guide w lanes hold
// the RNG state between batches, then the inverse hit count and hit count respectively. That of the
// colour counts the samples that met fur.
struct Output { float4 color; float4 albedo; float4 normal; float4 squares; };
struct Attr { float4 n0, n1, n2; }; // n0.w = bitcast material index, n1.w = bitcast edge index
struct LightSample { float3 wi; float dist; float3 radiance; float pdf; }; // dist <= 0 if invalid, radiance pre-divided by pdf

inline float max3(float3 v) { return max(max(v.x, v.y), v.z); }
inline float lum(float3 c) { return dot(c, float3(0.2126f, 0.7152f, 0.0722f)); }
inline float3 unit(float3 v) { return v * rsqrt(max(dot(v,v), 1e-30f)); }
inline float3 unit_or_z(float3 v) { float d = dot(v, v); return d > 1e-30f ? v * rsqrt(d) : float3(0.0f, 0.0f, 1.0f); }
inline void onb(float3 n, thread float3 &t, thread float3 &b) {
    float s = n.z >= 0.0f ? 1.0f : -1.0f;
    float a = -1.0f / (s + n.z), h = n.x * n.y * a;
    t = float3(1.0f + s * n.x * n.x * a, s*h, -s*n.x);
    b = float3(h, s + n.y*n.y*a, -n.y);
}
// Directions that turn with the triangle whose sides are e1 and e2.
inline float3x3 triangle_frame(float3 e1, float3 e2) {
    float3 x = unit(e1), z = unit(cross(e1, e2));
    return float3x3(x, cross(z, x), z);
}

inline float4 mat_pixel4(ImageInfo im, const device float4 *pixels, uint3 copy, float x, float y) {
    uint i = copy.x + (uint(y) % copy.z) * copy.y + uint(x) % copy.y;
    return pixels[im.offset + min(i, max(im.length, 1u) - 1u)];
}

inline float4 mat_around4(ImageInfo im, const device float4 *pixels, uint3 copy, float2 uv) {
    float x = fract(uv.x) * float(copy.y) + float(copy.y) - 0.5f;
    float y = (1.0f - fract(uv.y)) * float(copy.z) + float(copy.z) - 0.5f;
    return mix(mix(mat_pixel4(im, pixels, copy, x, y), mat_pixel4(im, pixels, copy, x + 1.0f, y), fract(x)),
               mix(mat_pixel4(im, pixels, copy, x, y + 1.0f), mat_pixel4(im, pixels, copy, x + 1.0f, y + 1.0f), fract(x)), fract(y));
}

inline uint3 mat_smaller(uint3 copy) { return uint3(copy.x + copy.y*copy.z, max(copy.y/2u, 1u), max(copy.z/2u, 1u)); }

inline float4 mat_sheet4(ImageInfo im, const device float4 *pixels, thread const Sheet &sheet, float3 offset) {
    if (!im.width || !im.height || !im.length) return float4(0.0f, 0.0f, 0.0f, 1.0f);
    float2 uv = sheet.at.xy + float2(dot(offset, sheet.u) / float(im.width), dot(offset, sheet.v) / float(im.height));
    if (!isfinite(uv.x) || !isfinite(uv.y)) return float4(0.0f, 0.0f, 0.0f, 1.0f);
    float n = sheet.at.z * float(max(im.width, im.height));
    uint3 copy = uint3(0u, im.width, im.height);
    for (; n >= 2.0f && copy.x < im.length; n *= 0.5f) copy = mat_smaller(copy);
    float4 c = mat_around4(im, pixels, copy, uv);
    return n > 1.0f ? mix(c, mat_around4(im, pixels, mat_smaller(copy), uv), saturate(n - 1.0f)) : c;
}

inline float3 mat_sheet(ImageInfo im, const device float4 *pixels, thread const Sheet &sheet, float3 offset) {
    return mat_sheet4(im, pixels, sheet, offset).xyz;
}

inline float pom_sample_h(ImageInfo im, const device float4 *pixels, float2 uv, float fp) {
    if (!im.width || !im.height || !im.length || !isfinite(uv.x) || !isfinite(uv.y)) return 1.0f;
    float n = fp * float(max(im.width, im.height));
    uint3 copy = uint3(0u, im.width, im.height);
    for (; n >= 2.0f && copy.x < im.length; n *= 0.5f) copy = mat_smaller(copy);
    float h0 = mat_around4(im, pixels, copy, uv).w;
    float t = saturate(n - 1.0f);
    return t > 0.0f ? mix(h0, mat_around4(im, pixels, mat_smaller(copy), uv).w, t) : h0;
}

// Steep POM raymarch (8..16 steps) + 4-step binary refinement + linear interpolation (matches src/pom.rt).
inline PomInfo pom_march(ImageInfo im, const device float4 *pixels, uint img_id,
                         thread const Sheet &sheet, float3 n, float3 d, float pom) {
    PomInfo out = { float3(0.0f), float3(0.0f), float3(0.0f), float3(0.0f), 1.0f, 0.0f, 0u };
    if (pom <= 0.0f || sheet.at.z <= 0.0f || !im.width || !im.height || !im.length) return out;
    float3 nb = unit_or_z(n);
    float3 tp = sheet.u - nb * dot(sheet.u, nb);
    float3 t, b_fb;
    onb(nb, t, b_fb);
    if (dot(tp, tp) > 1e-12f) t = unit(tp);
    float3 bp = sheet.v - nb * dot(sheet.v, nb) - t * dot(sheet.v, t);
    float3 b = dot(bp, bp) > 1e-12f ? unit(bp) : cross(nb, t);
    float3 v = -d;
    float vz = max(dot(v, nb), 0.15f);
    float scale = pom / vz;
    float2 duv_tot = float2(-dot(v, t), -dot(v, b)) * scale;
    uint steps = uint(clamp(round(16.0f - 8.0f * saturate(vz)), 8.0f, 16.0f));
    float inv_s = 1.0f / float(steps);
    float2 duv = duv_tot * inv_s;
    float fp = sheet.at.z;
    float2 cuv = sheet.at.xy, puv = cuv;
    float cl = 0.0f, pl = 0.0f;
    float cd = 1.0f - pom_sample_h(im, pixels, cuv, fp), pd = cd;
    for (uint i = 0u; i < steps; ++i) {
        if (cl >= cd) break;
        puv = cuv; pl = cl; pd = cd;
        cuv += duv; cl += inv_s;
        cd = 1.0f - pom_sample_h(im, pixels, cuv, fp);
    }
    float2 fuv = cuv;
    float h0 = saturate(1.0f - cd);
    if (cl > 0.0f) {
        float2 luv = puv, huv = cuv;
        float ll = pl, hl = cl, ld = pd, hd = cd;
        for (uint j = 0u; j < 4u; ++j) {
            float2 muv = 0.5f * (luv + huv);
            float ml = 0.5f * (ll + hl);
            float md = 1.0f - pom_sample_h(im, pixels, muv, fp);
            if (ml < md) { luv = muv; ll = ml; ld = md; } else { huv = muv; hl = ml; hd = md; }
        }
        float before = ld - ll, after = hl - hd;
        float w = saturate(before / max(before + after, 1e-6f));
        fuv = luv + (huv - luv) * w;
        h0 = saturate(pom_sample_h(im, pixels, fuv, fp));
    }
    out.uv = float3(fuv, fp); out.h0 = h0; out.pom = pom;
    out.t = t; out.b = b; out.n = nb; out.img = img_id;
    return out;
}

// 8-step soft POM self-shadowing along tangent-space direct light direction wi (matches src/pom.rt).
inline float pom_shadow(thread const PomInfo &info, ImageInfo im, const device float4 *pixels, float3 wi) {
    if (info.img == 0u || info.pom <= 0.0f || info.h0 >= 0.999f) return 1.0f;
    float lz = dot(wi, info.n);
    if (lz <= 1e-4f) return 1.0f;
    float dh = 1.0f - info.h0;
    float sc = info.pom * dh / max(lz, 0.15f);
    float2 span = float2(dot(wi, info.t), dot(wi, info.b)) * sc;
    float occ = 0.0f;
    for (uint i = 0u; i < 8u; ++i) {
        float t = (float(i) + 0.5f) * 0.125f;
        float hs = pom_sample_h(im, pixels, info.uv.xy + span * t, info.uv.z);
        occ = max(occ, (hs - (info.h0 + dh * t)) * (1.0f - t) * 4.5f);
    }
    return saturate(1.0f - occ);
}
