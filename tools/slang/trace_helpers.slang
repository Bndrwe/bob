// Bob path-tracing helper routines: material_at (UV + rest pose), emissive/direct sampling, SSS walk.
module trace_helpers;

import shared;
import random;
import bsdf;
import materials;
import lights;
import intersect;

public float3 limit_energy(float3 v, float cap) {
    float peak = max3(v);
    return cap > 0.0f && peak > cap ? v * (cap / peak) : v;
}

public Mat material_at(StructuredBuffer<float4> vertices,
                       StructuredBuffer<Attr> attrs,
                       StructuredBuffer<float4> edges,
                       StructuredBuffer<ImageInfo> info,
                       StructuredBuffer<float4> pixels,
                       RawMat raw, float3 p, inout float3 n,
                       uint tri, float3 d, float fp, float pix, out PomInfo pom_out, float hit_ao = 1.0f) {
    uint rest = asuint(raw.sssRadius.w);
    Sheet sheet;
    sheet.at = float3(0.0f); sheet.u = float3(0.0f); sheet.v = float3(0.0f);
    if (rest == 0u && raw.pattern.w >= 0.0f) {
        return eval_material(raw, p, n, d, fp, info, pixels, sheet, pom_out, hit_ao);
    }
    uint vb = 3u * tri;
    float3 v0 = vertices[vb].xyz;
    uint first = 3u * asuint(attrs[tri].n1.w);
    float3 e1 = vertices[vb + 1u].xyz - v0, e2 = vertices[vb + 2u].xyz - v0, q = p - v0;
    float3 z = cross(e1, e2);
    float area = max(dot(z, z), 1e-30f);
    float2 uv = float2(dot(cross(q, e2), z), dot(cross(e1, q), z)) / area;
    if (raw.pattern.w < 0.0f) {
        uint tb = first + uint(-raw.pattern.w);
        float3 at = edges[tb].xyz, t1 = edges[tb + 1u].xyz, t2 = edges[tb + 2u].xyz;
        float3 s1 = t1 - at, s2 = t2 - at;
        if (at.z * t1.z * t2.z > 0.0f) {
            float turn = s1.x * s2.y - s2.x * s1.y;
            float3 u = e1 * s2.y - e2 * s1.y, v = e2 * s1.x - e1 * s2.x;
            sheet.at = at + s1 * uv.x + s2 * uv.y;
            sheet.at.z = max(pix * abs(turn) / max(min(length(u), length(v)), 1e-30f), 1e-9f);
            sheet.u = unit_or_z(turn < 0.0f ? -u : u);
            sheet.v = unit_or_z(turn < 0.0f ? -v : v);
        }
    }
    if (rest == 0u) return eval_material(raw, p, n, d, fp, info, pixels, sheet, pom_out, hit_ao);
    uint rb = first + rest;
    float3 a = edges[rb].xyz, r1 = edges[rb + 1u].xyz - a, r2 = edges[rb + 2u].xyz - a;
    Mat3 from_f = triangle_frame(e1, e2), to_f = triangle_frame(r1, r2);
    n = mat3_mul(to_f, mat3_tmul(from_f, n));
    sheet.u = mat3_mul(to_f, mat3_tmul(from_f, sheet.u));
    sheet.v = mat3_mul(to_f, mat3_tmul(from_f, sheet.v));
    Mat m = eval_material(raw, a + r1 * uv.x + r2 * uv.y, n, mat3_mul(to_f, mat3_tmul(from_f, d)), fp, info, pixels, sheet, pom_out, hit_ao);
    m.bt = mat3_mul(from_f, mat3_tmul(to_f, m.bt));
    n = mat3_mul(from_f, mat3_tmul(to_f, n));
    if (pom_out.img > 0u) {
        pom_out.t = mat3_mul(from_f, mat3_tmul(to_f, pom_out.t));
        pom_out.b = mat3_mul(from_f, mat3_tmul(to_f, pom_out.b));
        pom_out.n = mat3_mul(from_f, mat3_tmul(to_f, pom_out.n));
    }
    return m;
}

public LightSample emissive_sample(Config cfg,
                                   StructuredBuffer<float4> vertices,
                                   StructuredBuffer<Attr> attrs,
                                   StructuredBuffer<float4> edges,
                                   StructuredBuffer<RawMat> materials,
                                   StructuredBuffer<Emitter> emitters,
                                   StructuredBuffer<ImageInfo> info,
                                   StructuredBuffer<float4> pixels,
                                   float3 p, inout Rng rng) {
    float total = cfg.params.w;
    float x = rng.f() * total;
    uint lo = 0u, hi = cfg.counts.z - 1u;
    while (lo < hi) {
        uint mid = lo + ((hi - lo) >> 1u);
        if (emitters[mid].cdf < x) lo = mid + 1u;
        else hi = mid;
    }
    Emitter e = emitters[lo];
    uint vb = e.tri * 3u;
    float u = sqrt(rng.f());
    float r = rng.f();
    float3 q = lerp(vertices[vb].xyz, lerp(vertices[vb + 1u].xyz, vertices[vb + 2u].xyz, r), u);
    float3 dv = q - p;
    float dsq = dot(dv, dv);
    if (dsq < 1e-12f) return empty_light_sample();
    float dist = sqrt(dsq);
    float3 wi = dv / dist;
    float3 ng = geometric_normal(vertices, e.tri);
    RawMat raw = materials[asuint(attrs[e.tri].n0.w)];
    bool ds = (raw.images.w & 4u) != 0u;
    float co = ds ? abs(dot(ng, wi)) : -dot(ng, wi);
    if (co <= 1e-6f) return empty_light_sample();
    float pdf = e.lum * dsq / (total * co);
    float3 le = raw.emission.xyz;
    if (raw.pattern.x != 0.0f || raw.images.x > 0u) {
        float3 n = ng;
        PomInfo unused_pom;
        le = material_at(vertices, attrs, edges, info, pixels, raw, q, n, e.tri, wi, 1000.0f, 0.0f, unused_pom).emit;
    }
    LightSample ls;
    ls.wi = wi; ls.dist = dist * (1.0f - 1e-5f); ls.radiance = le / pdf; ls.pdf = pdf;
    return ls;
}

public float3 direct_sample(Config cfg,
                            StructuredBuffer<float4> vertices,
                            StructuredBuffer<Attr> attrs,
                            StructuredBuffer<float4> edges,
                            StructuredBuffer<RawMat> materials,
                            StructuredBuffer<Light> lights,
                            StructuredBuffer<Emitter> emitters,
                            StructuredBuffer<ImageInfo> info,
                            StructuredBuffer<float4> pixels,
                            Mat m, float3 p, float3 n, float3 ng, float3 wo, float3 probs,
                            float trans_w, float3 trans_tint,
                            inout Rng rng, uint index, out float3 wi, out float dist) {
    LightSample ls;
    if (index < cfg.counts.y) {
        ls = sample_light(lights[index], p, rng);
    } else if (index == cfg.counts.y && cfg.world.image.x != 0u) {
        float3 env_wi = sample_env(cfg.world, rng, pixels);
        float pdf = env_pdf(cfg.world, env_wi, pixels);
        wi = env_wi;
        dist = 0.0f;
        if (pdf <= 0.0f) return float3(0.0f);
        ls.wi = env_wi; ls.dist = 1e30f; ls.radiance = environment(cfg.world, env_wi, pixels) / pdf; ls.pdf = pdf;
    } else {
        ls = emissive_sample(cfg, vertices, attrs, edges, materials, emitters, info, pixels, p, rng);
    }
    wi = ls.wi;
    dist = ls.dist;
    if (ls.dist <= 0.0f) return float3(0.0f);
    float side = dot(ls.wi, ng);
    if (side <= 0.0f) {
        if (trans_w <= 0.0f || side >= 0.0f) return float3(0.0f);
        float nl = -side;
        return trans_tint * (trans_w * nl / PI) * ls.radiance;
    }
    float3 f = eval_opaque(m, n, wo, ls.wi);
    if (max3(f) <= 0.0f) return float3(0.0f);
    float weight = ls.pdf > 0.0f ? power_heuristic(ls.pdf, pdf_opaque(m, n, wo, ls.wi, probs)) : 1.0f;
    return f * ls.radiance * weight;
}

public float light_share(Light l, Mat m, float3 p, float3 n, float3 wo) {
    float share = light_guess(l, p, n, false);
    if (m.lam || m.rough > 0.4f || share <= 0.0f) return share;
    float3 wi = uint(l.pos.w) == 3u ? -l.dir.xyz : unit(l.pos.xyz - p);
    return share * (1.0f + 3.0f * max3(eval_opaque(m, n, wo, wi)) / max(dot(n, wi), 0.05f));
}

public float3 sample_diffuse(float3 n, inout Rng rng) {
    float2 r = rng.pair();
    return cosine_sample(n, r.x, r.y);
}

public bool scatter(Config cfg,
                    StructuredBuffer<float4> vertices,
                    StructuredBuffer<Attr> attrs,
                    StructuredBuffer<float4> edges,
                    StructuredBuffer<RawMat> materials,
                    RaytracingAccelerationStructure geometry,
                    RawMat raw, inout Mat m, inout Hit s, inout float3 n, inout float3 wo,
                    inout float3 beta, inout Rng rng) {
    float weight = saturate(raw.fx.w) * (1.0f - m.metallic);
    if (rng.f() >= 0.5f * weight) {
        m.base *= 1.0f - weight;
        beta /= 1.0f - 0.5f * weight;
        return true;
    }
    float3 alb = saturate(max3(raw.sssColor.xyz) > 0.0f ? raw.sssColor.xyz : m.base);
    float3 a = min(alb, float3(0.999f));
    float3 extinction = 1.0f / max(raw.sssRadius.xyz, float3(1e-7f));
    float3 sigma = extinction * (1.0f - exp(a * (-5.09406f + a * (2.61188f - a * 4.31805f))));
    float3 w = (1.0f - fresnel_dielectric(dot(n, wo), m.ior)) / (0.8f + 0.2f * alb);
    float2 r = rng.pair();
    float3 d = cosine_sample(-s.ng, r.x, r.y / (m.ior * m.ior));
    float3 o = s.p - s.ng * epsilon_at(s.p);
    for (uint i = 0u; i < 256u; ++i) {
        uint k = min(uint(rng.f() * 3.0f), 2u);
        float dist = -log(1.0f - rng.f()) / extinction[k];
        Hit exit_hit;
        bool hit = surface(cfg, vertices, attrs, edges, materials, geometry, o, d, dist, exit_hit);
        float3 tr = exp(-extinction * (hit ? exit_hit.t : dist));
        if (hit) {
            beta *= w * tr * (6.0f / max(tr.x + tr.y + tr.z, 1e-30f));
            s = exit_hit;
            s.ng = -s.ng;
            s.n = n = wo = -s.n;
            m.lam = true;
            m.base = float3(1.0f);
            m.metallic = m.clearcoat = 0.0f;
            m.rough = m.asp = 1.0f;
            return true;
        }
        float3 pd = extinction * tr;
        w *= sigma * tr * (3.0f / max(pd.x + pd.y + pd.z, 1e-30f));
        o += d * dist;
        float z = 1.0f - 2.0f * rng.f();
        float rad = sqrt(max(1.0f - z * z, 0.0f));
        float angle = 2.0f * PI * rng.f();
        d = float3(rad * cos(angle), rad * sin(angle), z);
    }
    return false;
}
