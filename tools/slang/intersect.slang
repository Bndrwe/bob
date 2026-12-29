// Bob TLAS RayQuery intersection, analytic ground, Inner AO, Vertex-RGB, cutout/glass visibility.
module intersect;

import shared;
import bsdf;
import materials;
import proc_plumage;

public struct Hit {
    public float3 p;
    public float3 n;
    public float3 ng;
    public float3 vcol;
    public float t;
    public float ao;
    public uint mat;
    public uint tri;
    public bool front;
};

public float epsilon_at(float3 p) { return 1e-5f * (1.0f + length(p)); }

public float floor_distance(Config cfg, float3 o, float3 d, float maxT) {
    if (cfg.counts.x != 0xffffffffu && abs(d.z) > 1e-12f) {
        float t = (cfg.params.x - o.z) / d.z;
        if (t > 1e-7f && t < maxT) return t;
    }
    return maxT;
}

public float3 geometric_normal(StructuredBuffer<float4> vertices, uint tri) {
    uint base = 3u * tri;
    return unit(cross(vertices[base + 1u].xyz - vertices[base].xyz,
                      vertices[base + 2u].xyz - vertices[base].xyz));
}

public bool surface(Config cfg,
                    StructuredBuffer<float4> vertices,
                    StructuredBuffer<Attr> attrs,
                    StructuredBuffer<float4> edges,
                    StructuredBuffer<RawMat> materials,
                    RaytracingAccelerationStructure geometry,
                    float3 o, float3 d, float maxT, out Hit s, float minT = 1e-7f) {
    s.p = float3(0.0f); s.n = float3(0.0f); s.ng = float3(0.0f);
    s.vcol = float3(1.0f); s.t = 0.0f; s.ao = 1.0f;
    s.mat = 0u; s.tri = 0u; s.front = true;

    float floorT = floor_distance(cfg, o, d, maxT);
    if (floorT < minT) floorT = maxT;
    float reach = floorT;
    if (floorT < maxT) {
        reach -= 2e-6f * floorT + 2.5e-7f * (abs(o.z) + abs(cfg.params.x)) / abs(d.z);
    }
    if (cfg.counts.w > 0u && reach > minT) {
        RayDesc ray;
        ray.Origin = o;
        ray.Direction = d;
        ray.TMin = minT;
        ray.TMax = reach;
        RayQuery<RAY_FLAG_FORCE_OPAQUE> q;
        q.TraceRayInline(geometry, RAY_FLAG_NONE, 0xFF, ray);
        q.Proceed();
        if (q.CommittedStatus() == COMMITTED_TRIANGLE_HIT) {
            uint tri = q.CommittedPrimitiveIndex();
            Attr at = attrs[tri];
            float2 uv = q.CommittedTriangleBarycentrics();
            float3 bary = float3(1.0f - uv.x - uv.y, uv.x, uv.y);
            float3 ng = geometric_normal(vertices, tri);
            float3 n = unit(at.n0.xyz * bary.x + at.n1.xyz * bary.y + at.n2.xyz * bary.z);
            s.mat = asuint(at.n0.w);
            s.tri = tri;
            uint aop = asuint(at.n2.w);
            s.ao = dot(float3(float(aop & 255u), float((aop >> 8u) & 255u), float((aop >> 16u) & 255u)), bary) * (1.0f / 255.0f);
            uint edge = asuint(at.n1.w);
            if ((aop & (1u << 24u)) != 0u && edge != 0xffffffffu) {
                uint eb = 3u * edge;
                s.vcol = edges[eb].xyz * bary.x + edges[eb + 1u].xyz * bary.y + edges[eb + 2u].xyz * bary.z;
            } else if (edge != 0xffffffffu) {
                float radius = materials[s.mat].fx.x;
                uint vb = 3u * tri;
                float3 v0 = vertices[vb].xyz;
                float3 e1 = vertices[vb + 1u].xyz - v0, e2 = vertices[vb + 2u].xyz - v0;
                float3 sides = float3(length(e2 - e1), length(e2), length(e1));
                float3 dist = bary * length(cross(e1, e2)) / max(sides, float3(1e-30f));
                uint eb = 3u * edge;
                for (uint k = 0u; k < 3u; ++k) {
                    float3 nb = edges[eb + k].xyz;
                    if (dist[k] < radius && dot(nb, nb) > 0.0f) {
                        n = lerp(n, nb, 0.5f - 0.5f * dist[k] / radius);
                    }
                }
                n = unit(n);
            }
            s.t = q.CommittedRayT();
            s.p = o + d * s.t;
            s.front = dot(ng, d) < 0.0f;
            s.ng = s.front ? ng : -ng;
            if (dot(n, s.ng) < 0.0f) n = -n;
            float cv = -dot(n, d);
            s.n = cv < 0.02f ? unit(n - d * (0.02f - cv)) : n;
            return true;
        }
    }
    if (floorT >= maxT) return false;
    s.p = o + d * floorT;
    s.t = floorT;
    s.front = d.z < 0.0f;
    s.n = s.ng = float3(0.0f, 0.0f, s.front ? 1.0f : -1.0f);
    s.mat = cfg.counts.x;
    return true;
}

public float3 passes(StructuredBuffer<float4> vertices,
                     StructuredBuffer<Attr> attrs,
                     StructuredBuffer<float4> edges,
                     StructuredBuffer<RawMat> materials,
                     StructuredBuffer<ImageInfo> info,
                     StructuredBuffer<float4> pixels,
                     uint tri, float2 bary_uv, float3 p, float3 d, float distance) {
    Attr at = attrs[tri];
    RawMat m = materials[asuint(at.n0.w)];
    float alpha = saturate(m.color.w);
    uint cutoff_u8 = (m.images.w >> 8u) & 255u;
    if (m.images.x > 0u && (cutoff_u8 > 0u || m.color.w < 1.0f)) {
        float tex_a = 1.0f;
        if (m.pattern.w < 0.0f) {
            uint tb = 3u * asuint(at.n1.w) + uint(-m.pattern.w);
            float3 t0 = edges[tb].xyz, t1 = edges[tb + 1u].xyz, t2 = edges[tb + 2u].xyz;
            float3 s1 = t1 - t0, s2 = t2 - t0;
            if (t0.z * t1.z * t2.z > 0.0f) {
                float2 uv = (t0 + s1 * bary_uv.x + s2 * bary_uv.y).xy;
                if (isfinite(uv.x) && isfinite(uv.y)) {
                    ImageInfo im = info[m.images.x - 1u];
                    if (im.width != 0u && im.height != 0u && im.length != 0u) {
                        tex_a = saturate(mat_around4(im, pixels, uint3(0u, im.width, im.height), uv).w);
                    }
                }
            }
        } else {
            float tile = max(m.pattern.w, 1e-3f);
            tex_a = saturate(mat_photo4(info[m.images.x - 1u], pixels, p, float3(0.0f), geometric_normal(vertices, tri), tile).w);
        }
        alpha *= tex_a;
    }
    if ((m.images.w & FLAG_PROC_DOWN_SHELL) != 0u) {
        float3 bary = float3(1.0f - bary_uv.x - bary_uv.y, bary_uv.x, bary_uv.y);
        uint aop = asuint(at.n2.w);
        float hit_ao = dot(float3(float(aop & 255u), float((aop >> 8u) & 255u), float((aop >> 16u) & 255u)), bary) * (1.0f / 255.0f);
        float3 n_hit = unit(at.n0.xyz * bary.x + at.n1.xyz * bary.y + at.n2.xyz * bary.z);
        float3 p_eval = p;
        uint rest = asuint(m.sssRadius.w);
        if (rest > 0u) {
            uint vb = 3u * tri;
            float3 v0 = vertices[vb].xyz;
            float3 e1 = vertices[vb + 1u].xyz - v0, e2 = vertices[vb + 2u].xyz - v0;
            uint rb = 3u * asuint(at.n1.w) + rest;
            float3 a = edges[rb].xyz, r1 = edges[rb + 1u].xyz - a, r2 = edges[rb + 2u].xyz - a;
            Mat3 from_f = triangle_frame(e1, e2), to_f = triangle_frame(r1, r2);
            n_hit = mat3_mul(to_f, mat3_tmul(from_f, n_hit));
            p_eval = a + r1 * bary_uv.x + r2 * bary_uv.y;
        }
        alpha *= eval_down_alpha(m, p_eval - m.tex.xyz, n_hit, hit_ao);
    }
    if (cutoff_u8 > 0u) {
        alpha = alpha < float(cutoff_u8) * (1.0f / 255.0f) ? 0.0f : 1.0f;
    }
    float tm = alpha * saturate(m.pbr.z) * (1.0f - saturate(m.pbr.x));
    if (alpha >= 1.0f && tm <= 0.0f) return float3(0.0f);
    float c = dot(geometric_normal(vertices, tri), d);
    float ior = max(1.0001f, m.pbr.w);
    float fr = fresnel_dielectric(abs(c), (c < 0.0f || m.finish.w > 0.0f) ? ior : 1.0f / ior);
    float3 tint = float3(1.0f);
    if (m.finish.w > 0.0f) {
        if (c >= 0.0f) tint = pow(max(m.color.xyz, float3(1e-4f)), float3(distance / m.finish.w));
    } else if (c < 0.0f) {
        tint = m.color.xyz;
    }
    return float3(1.0f - alpha) + tint * (tm * (1.0f - fr));
}

public float3 visibility(Config cfg,
                         StructuredBuffer<float4> vertices,
                         StructuredBuffer<Attr> attrs,
                         StructuredBuffer<float4> edges,
                         StructuredBuffer<RawMat> materials,
                         StructuredBuffer<ImageInfo> info,
                         StructuredBuffer<float4> pixels,
                         RaytracingAccelerationStructure geometry,
                         float3 o, float3 d, float maxT) {
    if (floor_distance(cfg, o, d, maxT) < maxT) {
        RawMat gm = materials[cfg.counts.x];
        if (gm.color.w >= 1.0f && (gm.pbr.z <= 0.0f || gm.pbr.x >= 1.0f)) return float3(0.0f);
    }
    if (cfg.counts.w == 0u) return float3(1.0f);
    bool opaque = cfg.options.z != 0u;
    if (opaque) {
        RayDesc ray;
        ray.Origin = o;
        ray.Direction = d;
        ray.TMin = 1e-7f;
        ray.TMax = maxT;
        RayQuery<RAY_FLAG_FORCE_OPAQUE | RAY_FLAG_ACCEPT_FIRST_HIT_AND_END_SEARCH> q;
        q.TraceRayInline(geometry, RAY_FLAG_NONE, 0xFF, ray);
        q.Proceed();
        return q.CommittedStatus() == COMMITTED_TRIANGLE_HIT ? float3(0.0f) : float3(1.0f);
    }
    float3 tr = float3(1.0f);
    float lo = 1e-7f;
    for (uint i = 0u; i < cfg.counts.w && lo < maxT; ++i) {
        RayDesc ray;
        ray.Origin = o;
        ray.Direction = d;
        ray.TMin = lo;
        ray.TMax = maxT;
        RayQuery<RAY_FLAG_FORCE_OPAQUE> q;
        q.TraceRayInline(geometry, RAY_FLAG_NONE, 0xFF, ray);
        q.Proceed();
        if (q.CommittedStatus() != COMMITTED_TRIANGLE_HIT) return tr;
        float hitT = q.CommittedRayT();
        tr *= passes(vertices, attrs, edges, materials, info, pixels,
                     q.CommittedPrimitiveIndex(), q.CommittedTriangleBarycentrics(),
                     o + d * hitT, d, hitT);
        if (max3(tr) < 1e-3f) return float3(0.0f);
        lo = asfloat(asuint(hitT) + 1u);
    }
    return tr;
}
