// Bob analytic lights, physical sky, HDRI environment sampling & exponential fog (matches src/render.rt).
module lights;

import shared;
import random;
import materials;

public float sun_cap(Light l) {
    float s = sin(min(180.0f, l.tangent.w) * (PI / 720.0f));
    float cap = 2.0f * s * s;
    return cap * (2.0f * PI) > 1e-9f ? cap : 0.0f;
}

public float light_shape(Light l, float2 uv) {
    if (l.shape.w == 0.0f) return 1.0f;
    float2 f = 1.0f - uv * uv * uv * uv;
    float k = 1.5625f * f.x * f.y;
    if (l.shape.w == 1.0f) return k;
    return min(abs(uv.x), abs(uv.y)) < 0.05f ? 0.05f * k : 1.13f * k;
}

public LightSample sample_light(Light l, float3 p, inout Rng rng) {
    uint kind = uint(l.pos.w);
    if (kind == 3u) {
        float cap = sun_cap(l);
        float q = rng.f() * cap;
        float r = sqrt(max(0.0f, q * (2.0f - q)));
        float phi = 2.0f * PI * rng.f();
        float3 wi = unit(r * (l.tangent.xyz * cos(phi) + l.bitangent.xyz * sin(phi))
                         - l.dir.xyz * (1.0f - q));
        float pdf = cap > 0.0f ? 1.0f / (2.0f * PI * cap) : 0.0f;
        LightSample s;
        s.wi = wi; s.dist = 1e30f; s.radiance = l.color.xyz * l.color.w; s.pdf = pdf;
        return s;
    }
    if (kind == 2u) {
        float width = l.dir.w, height = l.shape.z;
        float u = (rng.f() - 0.5f) * width;
        float v = (rng.f() - 0.5f) * height;
        float3 d = (l.pos.xyz - p) + l.tangent.xyz * u + l.bitangent.xyz * v;
        float dist2 = dot(d, d);
        if (dist2 < 1e-18f) return empty_light_sample();
        float dist = sqrt(dist2);
        float3 wi = d / dist;
        float cosine = -dot(wi, l.dir.xyz);
        if (cosine <= 1e-6f) return empty_light_sample();
        float pdf = dist2 / (cosine * width * height);
        LightSample s;
        s.wi = wi;
        s.dist = dist * (1.0f - 1e-6f) - 1e-6f;
        s.radiance = l.le.xyz * light_shape(l, 2.0f * float2(u / width, v / height)) / pdf;
        s.pdf = pdf;
        return s;
    }

    float3 d = l.pos.xyz - p;
    if (l.tangent.w > 0.0f) {
        float z = 2.0f * rng.f() - 1.0f;
        float phi = 2.0f * PI * rng.f();
        float r = sqrt(max(0.0f, 1.0f - z * z));
        d += l.tangent.w * float3(r * cos(phi), r * sin(phi), z);
    }
    float dist2 = max(dot(d, d), 1e-8f);
    float dist = sqrt(dist2);
    float3 wi = d / dist;
    float intensity = l.color.w / (4.0f * PI * dist2);
    if (kind == 1u) {
        float ca = -dot(wi, l.dir.xyz);
        if (ca <= l.shape.x) return empty_light_sample();
        float st = saturate((ca - l.shape.x) / max(l.shape.y - l.shape.x, 1e-6f));
        intensity *= st * st * (3.0f - 2.0f * st);
    }
    LightSample s;
    s.wi = wi; s.dist = dist - 1e-4f; s.radiance = l.color.xyz * intensity; s.pdf = 0.0f;
    return s;
}

public float light_guess(Light l, float3 p, float3 n, bool round_all) {
    uint kind = uint(l.pos.w);
    float bright = l.color.x + l.color.y + l.color.z;
    if (kind == 3u) return bright * l.color.w * (round_all ? 1.0f : saturate(sqrt(2.0f * sun_cap(l)) - dot(n, l.dir.xyz)));
    float3 d = l.pos.xyz - p;
    float reach = l.tangent.w;
    float power = l.color.w * bright / (4.0f * PI);
    if (kind == 2u) {
        float cosine = -dot(d, l.dir.xyz);
        if (cosine <= 0.0f) return 0.0f;
        reach = 0.5f * length(float2(l.dir.w, l.shape.z));
        power = (l.le.x + l.le.y + l.le.z) * l.dir.w * l.shape.z * (cosine + 0.1f * reach) / sqrt(dot(d, d) + reach * reach);
    }
    float dist2 = max(dot(d, d), 1e-8f) + reach * reach, dist = sqrt(dist2);
    if (kind == 1u) {
        float st = saturate((-dot(d, l.dir.xyz) / dist - l.shape.x) / max(l.shape.y - l.shape.x, 1e-6f));
        power *= 0.02f + st;
    }
    return power / dist2 * (round_all ? 1.0f : saturate((dot(n, d) + reach) / dist));
}

public float hit_light(Light l, float3 o, float3 d, float tmax, float seg_t, out float shape) {
    shape = 1.0f;
    uint kind = uint(l.pos.w);
    if (kind == 2u) {
        float dn = dot(d, l.dir.xyz);
        if (dn >= -1e-9f) return 0.0f;
        float3 toLight = l.pos.xyz - o;
        float t = dot(toLight, l.dir.xyz) / dn;
        if (t <= 1e-6f || t >= tmax) return 0.0f;
        float3 q = d * t - toLight;
        float width = l.dir.w, height = l.shape.z;
        float2 uv = float2(dot(q, l.tangent.xyz) / width, dot(q, l.bitangent.xyz) / height) * 2.0f;
        if (abs(uv.x) > 1.0f || abs(uv.y) > 1.0f) return 0.0f;
        shape = light_shape(l, uv);
        float dist = t + seg_t;
        return dist * dist / (-dn * width * height);
    }
    if (kind == 3u && tmax >= 1e29f) {
        float cap = sun_cap(l);
        float3 delta = d + l.dir.xyz;
        if (dot(delta, delta) < 2.0f * cap) return 1.0f / (2.0f * PI * cap);
    }
    return 0.0f;
}

public float3 sky_tr(World w, float z, float k) {
    float elevation = max(z, 0.0f) * 800.0f;
    float airMass = 1601.0f / (sqrt(elevation * elevation + 1601.0f) + elevation);
    float3 scatter = float3(0.046f, 0.108f, 0.265f) + 0.023f * w.horizon.w;
    return exp(-airMass * (scatter * k + float3(0.03f, 0.035f, 0.002f)));
}

public float3 sky(World w, float3 d) {
    float z = d.z;
    float3 glow = w.glow.xyz * exp(-max(0.0f, z) / max(1e-3f, w.glow.w));
    if (w.horizon.w > 0.0f) {
        float3 s = w.sun.xyz;
        float cg = dot(d, s);
        float mie = 0.021f * w.horizon.w;
        float hg = 1.5776f - 1.52f * cg;
        float pm = mie * 0.0337f / (hg * sqrt(hg));
        float3 rayleigh = float3(0.046f, 0.108f, 0.265f);
        float3 scatter = rayleigh * (0.0597f * (1.0f + cg * cg)) + pm;
        float3 extinction = rayleigh + mie * 1.1f;
        float3 tv = sky_tr(w, z, 1.0f);
        float k = 1.0f - saturate(z);
        float3 ts = sky_tr(w, s.z, k * k * k * k) + 0.2f * sky_tr(w, s.z, 0.15f);
        float3 c = (scatter / extinction) * (1.0f - tv) * ts *
                   (4.0f * w.sun.w * w.top.w * smoothstep(-0.12f, 0.0f, s.z));
        return lerp(c, w.bottom.xyz * lum(c), sqrt(max(-z, 0.0f))) + glow;
    }
    float3 c = z >= 0.0f ? lerp(w.horizon.xyz, w.top.xyz, pow(z, 0.6f))
                         : lerp(w.horizon.xyz, w.bottom.xyz, pow(-z, 0.4f));
    c = c * w.top.w + glow;
    if (all(w.room.xyz == float3(0.0f))) return c;
    float t = 0.5f + 0.5f * dot(d, w.room.xyz);
    float v = mat_noise(d * float3(2.5f, 2.5f, 5.0f) + 7.3f).w;
    return c * lerp(float3(0.12f, 0.09f, 0.07f), float3(2.2f, 2.15f, 2.1f), t * t * t) * (0.2f + 1.6f * v * v);
}

public float2 env_pixel(World w, float3 d) {
    float r = length(d.xy);
    float phi = r > 0.0f ? atan2(d.y, d.x) : 0.0f;
    float u = 0.5f - (phi - w.hdri.x) / (2.0f * PI);
    float v = atan2(r, d.z) / PI;
    return float2(frac(u), saturate(v)) * float2(w.image.xy);
}

public float3 environment(World w, float3 d, StructuredBuffer<float4> pixels) {
    if (w.image.x == 0u) return sky(w, d);
    float2 pos = env_pixel(w, d) - 0.5f;
    pos.y = clamp(pos.y, 0.0f, float(w.image.y - 1u));
    float2 t = frac(pos);
    uint x0 = pos.x < 0.0f ? w.image.x - 1u : uint(pos.x);
    uint x1 = x0 + 1u == w.image.x ? 0u : x0 + 1u;
    uint row0 = w.image.z + uint(pos.y) * w.image.x;
    uint row1 = w.image.z + min(uint(pos.y) + 1u, w.image.y - 1u) * w.image.x;
    float3 a = lerp(pixels[row0 + x0].xyz, pixels[row0 + x1].xyz, t.x);
    float3 b = lerp(pixels[row1 + x0].xyz, pixels[row1 + x1].xyz, t.x);
    return lerp(a, b, t.y) * w.top.w;
}

public float env_pdf(World w, float3 d, StructuredBuffer<float4> pixels) {
    uint count = w.image.x * w.image.y;
    if (count == 0u) return 0.0f;
    uint2 xy = min(uint2(env_pixel(w, d)), w.image.xy - 1u);
    uint i = xy.y * w.image.x + xy.x;
    uint base = w.image.z;
    float weight = pixels[base + i].w - (i == 0u ? 0.0f : pixels[base + i - 1u].w);
    float total = pixels[base + count - 1u].w;
    float sinTheta = max(length(d.xy), 1e-6f);
    return total > 0.0f ? (weight / total) * float(count) / (2.0f * PI * PI * sinTheta) : 0.0f;
}

public float3 sample_env(World w, inout Rng rng, StructuredBuffer<float4> pixels) {
    uint count = w.image.x * w.image.y;
    if (count == 0u) return float3(0.0f, 0.0f, 1.0f);
    uint base = w.image.z;
    float u = rng.f() * pixels[base + count - 1u].w;
    uint lo = 0u, hi = count - 1u;
    while (lo < hi) {
        uint mid = lo + ((hi - lo) >> 1u);
        if (pixels[base + mid].w < u) lo = mid + 1u;
        else hi = mid;
    }
    float x = float(lo % w.image.x) + rng.f();
    float y = float(lo / w.image.x) + rng.f();
    float theta = PI * y / float(w.image.y);
    float phi = (0.5f - x / float(w.image.x)) * (2.0f * PI) + w.hdri.x;
    return float3(sin(theta) * cos(phi), sin(theta) * sin(phi), cos(theta));
}

public float murk(float thick, float high, float3 o, float3 d, float t) {
    if (high <= 0.0f) return thick * t;
    float lowerZ = o.z + min(d.z, 0.0f) * t;
    float a = abs(d.z) * t / high;
    float integral = a < 1e-3f ? t * (1.0f - 0.5f * a + a * a / 6.0f)
                               : (1.0f - exp(-a)) * high / abs(d.z);
    return thick * integral * exp(clamp(-lowerZ / high, -80.0f, 80.0f));
}

public void fog(World w, float3 o, float3 d, float tmax,
                inout float3 radiance, inout float3 beta) {
    if (w.bottom.w <= 0.0f) return;
    float tr = exp(-min(80.0f, murk(w.bottom.w, w.fog.w, o, d, tmax)));
    float3 color = w.horizon.w > 0.0f ? sky(w, unit(float3(d.xy, max(d.z, 0.03f))))
                                      : w.fog.xyz * w.top.w;
    radiance += beta * color * (1.0f - tr);
    beta *= tr < 1e-4f ? 0.0f : tr;
}
