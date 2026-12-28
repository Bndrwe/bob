// Bob Slang canonical shared types, math helpers, texture sheets & POM.
// All scene buffers use arrays of 16-byte vectors shared with Rust (RawMat=224B, Attr=48B, Config=272B).
module shared;

public static const float PI = 3.14159265358979323846f;

public struct RawMat {
    public float4 color;       // xyz linear base, w alpha
    public float4 secondary;   // xyz color2, w shader_scale
    public float4 emission;    // xyz emissive * emission_strength, w lit
    public float4 pbr;         // metallic, roughness, transmission, ior
    public float4 finish;      // clearcoat, sheen, aniso, depth
    public float4 pattern;     // sk as float, bump, snow, tscale
    public float4 fx;          // round, wear, dirt, sss
    public float4 edge;        // xyz edge tint, w rough_var
    public float4 tex;         // xyz bbox centre, w half-height
    public float4 sssRadius;   // w bitcast: rest-pose offset past first edge record
    public float4 sssColor;    // w bitcast: 1-based clearcoat image | (normal map << 16)
    public float4 grain;       // xyz direction the piece runs in, w finish (0/1=none, 2=solid, 3=cloth)
    public float4 thin;        // xyz thinnest way across, w finish frequency
    public uint4 images;       // xyz 1-based colour, roughness, bump, w brush|ds<<2|cutoff<<8|pom16<<16
};

public struct Sheet {
    public float3 at;
    public float3 u;
    public float3 v;
};

public struct PomInfo {
    public float3 uv;
    public float3 t;
    public float3 b;
    public float3 n;
    public float h0;
    public float pom;
    public uint img;
};

public PomInfo empty_pom() {
    PomInfo o;
    o.uv = float3(0.0f); o.t = float3(0.0f); o.b = float3(0.0f); o.n = float3(0.0f);
    o.h0 = 1.0f; o.pom = 0.0f; o.img = 0u;
    return o;
}

public struct Mat {
    public float3 base;
    public float metallic, rough, transmission, ior, clearcoat, sheen, f0;
    public float3 emit;
    public float alpha, cc_a;
    public float3 edge;
    public float asp;
    public float3 bt;          // brushed rough direction before projection, zero for default
    public bool lam;
};

public struct Light {
    public float4 pos;       // w type 0 point, 1 spot, 2 area, 3 sun
    public float4 dir;       // w area width
    public float4 tangent;   // w radius
    public float4 bitangent; // w cos_max
    public float4 color;     // w power
    public float4 le;        // w camera
    public float4 shape;     // cos_out, cos_in, area height, 1 softbox, 2 window
};

public struct World {
    public float4 top;       // w strength
    public float4 horizon;   // w physical
    public float4 bottom;    // w fog density
    public float4 sun;       // xyz sun_dir, w sun_strength
    public float4 glow;      // w glow_height
    public float4 fog;       // xyz fog_color, w fog_height
    public float4 hdri;      // x rotation radians; studio sweep: y, z middle, w radius (0 = none)
    public float4 room;      // xyz direction to studio window, 0 = no room
    public uint4 image;      // width (0 = no HDRI), height, pixel offset, pixel count
};

public struct Config {
    public float4 pos;     // w tan_half
    public float4 forward; // w ortho_h (zero for perspective)
    public float4 right;   // w aperture
    public float4 up;      // w focus
    public float4 params;  // ground z, clamp, pixel angle, emitter total
    public uint4 frame;    // width, height, samples, bounces
    public uint4 counts;   // ground material (0xffffffff = none), lights, emitters, triangles
    public uint4 options;  // seed low, seed high, all opaque, transparent background
    public World world;
};

public struct ImageInfo {
    public uint width;
    public uint height;
    public uint offset;
    public uint length;
};

public struct Emitter {
    public uint tri;
    public float cdf;
    public float lum;
    public float pad;
};

public struct Output {
    public float4 color;
    public float4 albedo;
    public float4 normal;
    public float4 squares;
};

public struct Attr {
    public float4 n0; // w = bitcast material index
    public float4 n1; // w = bitcast edge index
    public float4 n2; // w = bitcast packed AO + vcol flag
};

public struct LightSample {
    public float3 wi;
    public float dist;
    public float3 radiance;
    public float pdf;
};

public LightSample empty_light_sample() {
    LightSample s;
    s.wi = float3(0.0f); s.dist = 0.0f; s.radiance = float3(0.0f); s.pdf = 0.0f;
    return s;
}

public struct U32Param { public uint val; };
public struct U4Param { public uint4 val; };
public struct F4Param { public float4 val; };

// Column-vector 3x3 matrix to keep Metal and SPIR-V math 100% layout-independent.
public struct Mat3 {
    public float3 c0;
    public float3 c1;
    public float3 c2;
};

public float3 mat3_mul(Mat3 m, float3 v) {
    return m.c0 * v.x + m.c1 * v.y + m.c2 * v.z;
}

public float3 mat3_tmul(Mat3 m, float3 v) {
    return float3(dot(m.c0, v), dot(m.c1, v), dot(m.c2, v));
}

public float max3(float3 v) { return max(max(v.x, v.y), v.z); }
public float lum(float3 c) { return dot(c, float3(0.2126f, 0.7152f, 0.0722f)); }
public float3 unit(float3 v) { return v * rsqrt(max(dot(v, v), 1e-30f)); }
public float3 unit_or_z(float3 v) { float d = dot(v, v); return d > 1e-30f ? v * rsqrt(d) : float3(0.0f, 0.0f, 1.0f); }

public void onb(float3 n, out float3 t, out float3 b) {
    float s = n.z >= 0.0f ? 1.0f : -1.0f;
    float a = -1.0f / (s + n.z);
    float h = n.x * n.y * a;
    t = float3(1.0f + s * n.x * n.x * a, s * h, -s * n.x);
    b = float3(h, s + n.y * n.y * a, -n.y);
}

public Mat3 triangle_frame(float3 e1, float3 e2) {
    float3 x = unit(e1);
    float3 z = unit(cross(e1, e2));
    Mat3 m;
    m.c0 = x;
    m.c1 = cross(z, x);
    m.c2 = z;
    return m;
}

public float4 mat_pixel4(ImageInfo im, StructuredBuffer<float4> pixels, uint3 copy, float x, float y) {
    uint i = copy.x + (uint(y) % copy.z) * copy.y + uint(x) % copy.y;
    return pixels[im.offset + min(i, max(im.length, 1u) - 1u)];
}

public float4 mat_around4(ImageInfo im, StructuredBuffer<float4> pixels, uint3 copy, float2 uv) {
    float x = frac(uv.x) * float(copy.y) + float(copy.y) - 0.5f;
    float y = (1.0f - frac(uv.y)) * float(copy.z) + float(copy.z) - 0.5f;
    return lerp(
        lerp(mat_pixel4(im, pixels, copy, x, y), mat_pixel4(im, pixels, copy, x + 1.0f, y), frac(x)),
        lerp(mat_pixel4(im, pixels, copy, x, y + 1.0f), mat_pixel4(im, pixels, copy, x + 1.0f, y + 1.0f), frac(x)),
        frac(y)
    );
}

public uint3 mat_smaller(uint3 copy) {
    return uint3(copy.x + copy.y * copy.z, max(copy.y / 2u, 1u), max(copy.z / 2u, 1u));
}

public float4 mat_sheet4(ImageInfo im, StructuredBuffer<float4> pixels, Sheet sheet, float3 offset) {
    if (im.width == 0u || im.height == 0u || im.length == 0u) return float4(0.0f, 0.0f, 0.0f, 1.0f);
    float2 uv = sheet.at.xy + float2(dot(offset, sheet.u) / float(im.width), dot(offset, sheet.v) / float(im.height));
    if (!isfinite(uv.x) || !isfinite(uv.y)) return float4(0.0f, 0.0f, 0.0f, 1.0f);
    float n = sheet.at.z * float(max(im.width, im.height));
    uint3 copy = uint3(0u, im.width, im.height);
    for (; n >= 2.0f && copy.x < im.length; n *= 0.5f) copy = mat_smaller(copy);
    float4 c = mat_around4(im, pixels, copy, uv);
    return n > 1.0f ? lerp(c, mat_around4(im, pixels, mat_smaller(copy), uv), saturate(n - 1.0f)) : c;
}

public float3 mat_sheet(ImageInfo im, StructuredBuffer<float4> pixels, Sheet sheet, float3 offset) {
    return mat_sheet4(im, pixels, sheet, offset).xyz;
}

public float pom_sample_h(ImageInfo im, StructuredBuffer<float4> pixels, float2 uv, float fp) {
    if (im.width == 0u || im.height == 0u || im.length == 0u || !isfinite(uv.x) || !isfinite(uv.y)) return 1.0f;
    float n = fp * float(max(im.width, im.height));
    uint3 copy = uint3(0u, im.width, im.height);
    for (; n >= 2.0f && copy.x < im.length; n *= 0.5f) copy = mat_smaller(copy);
    float h0 = mat_around4(im, pixels, copy, uv).w;
    float t = saturate(n - 1.0f);
    return t > 0.0f ? lerp(h0, mat_around4(im, pixels, mat_smaller(copy), uv).w, t) : h0;
}

// Steep POM raymarch (8..16 steps) + 4-step binary refinement + linear interpolation (matches src/pom.rt).
public PomInfo pom_march(ImageInfo im, StructuredBuffer<float4> pixels, uint img_id,
                         Sheet sheet, float3 n, float3 d, float pom) {
    PomInfo o = empty_pom();
    if (pom <= 0.0f || sheet.at.z <= 0.0f || im.width == 0u || im.height == 0u || im.length == 0u) return o;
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
    o.uv = float3(fuv, fp); o.h0 = h0; o.pom = pom;
    o.t = t; o.b = b; o.n = nb; o.img = img_id;
    return o;
}

// 8-step soft POM self-shadowing along tangent-space direct light direction wi (matches src/pom.rt).
public float pom_shadow(PomInfo info, ImageInfo im, StructuredBuffer<float4> pixels, float3 wi) {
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
