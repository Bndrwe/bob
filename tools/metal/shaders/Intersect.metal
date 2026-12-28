// One hardware triangle acceleration structure. The infinite ground stays
// analytic so that huge planes do not diminish precision in small scenes.
#ifdef BOB_AIR
struct Air;
#endif
struct Scene {
    constant Config *cfg;
    device const float4 *vertices;
    device const Attr *attrs;
    device const float4 *edges;
    device const RawMat *materials;
    device const Light *lights;
    device const Emitter *emitters;
    device const ImageInfo *info;
    device const float4 *pixels;
    primitive_acceleration_structure geometry;
#ifdef BOB_AIR
    device const Air *air;
#endif
};

struct Hit {
    float3 p, n, ng, vcol;
    float t, ao;
    uint mat, tri;
    bool front;
#ifdef BOB_FUR
    bool strand;        // then tri is the piece, and ng the way it goes
    float along, off;
#endif
#ifdef BOB_AIR
    bool flake;         // then along is how much light goes on ahead, and off how bright it is
#endif
};

#ifdef BOB_FUR
#include "../../gpu/fur.h"
#endif

inline float epsilon_at(float3 p) { return 1e-5f * (1.0f + length(p)); }

inline float floor_distance(constant Config &cfg, float3 o, float3 d, float maxT) {
    if (cfg.counts.x != 0xffffffffu && abs(d.z) > 1e-12f) {
        float t = (cfg.params.x - o.z) / d.z;
        if (t > 1e-7f && t < maxT) return t;
    }
    return maxT;
}

inline float3 geometric_normal(const thread Scene &sc, uint tri) {
    const device float4 *v = sc.vertices + 3u * tri;
    return unit(cross(v[1].xyz - v[0].xyz, v[2].xyz - v[0].xyz));
}

inline bool surface(const thread Scene &sc, float3 o, float3 d, float maxT, thread Hit &s,
                    float minT = 1e-7f) {
    s.ao = 1.0f;
    s.vcol = float3(1.0f);
#ifdef BOB_FUR
    s.strand = false;
#endif
#ifdef BOB_AIR
    s.flake = false;
#endif
    float floorT = floor_distance(*sc.cfg, o, d, maxT);
    if (floorT < minT) floorT = maxT;
    // Ties go to the ground, as on the CPU: a part standing on it (water in a basin, a glass) is in
    // contact. Its underside then lies in the ground's plane but for the rounding of floats.
    float reach = floorT;
    if (floorT < maxT)
        reach -= 2e-6f*floorT + 2.5e-7f*(abs(o.z) + abs(sc.cfg->params.x)) / abs(d.z);
    if (sc.cfg->counts.w > 0u && reach > minT) {
        intersector<triangle_data> isect;
        isect.assume_geometry_type(geometry_type::triangle);
        isect.force_opacity(forced_opacity::opaque);
#ifdef BOB_ENTER_FIRST
        isect.enter_first();
#endif
        auto h = isect.intersect(ray(o, d, minT, reach), sc.geometry);
#ifdef BOB_FUR
        if (strand_hit(sc, o, d, minT, h.type != intersection_type::none ? h.distance : reach, s)) return true;
#endif
        if (h.type != intersection_type::none) {
            uint tri = h.primitive_id;
            const device Attr &at = sc.attrs[tri];
            float2 uv = h.triangle_barycentric_coord;
            float3 bary = float3(1.0f-uv.x-uv.y, uv);
            float3 ng = geometric_normal(sc, tri);
            float3 n = unit(at.n0.xyz*bary.x + at.n1.xyz*bary.y + at.n2.xyz*bary.z);
            s.mat = as_type<uint>(at.n0.w);
            s.tri = tri;
            uint aop = as_type<uint>(at.n2.w);
            s.ao = dot(float3(aop & 255u, (aop >> 8u) & 255u, (aop >> 16u) & 255u), bary) * (1.0f / 255.0f);
            uint edge = as_type<uint>(at.n1.w);
            if ((aop & (1u << 24u)) != 0u && edge != 0xffffffffu) {
                s.vcol = sc.edges[3u*edge].xyz*bary.x + sc.edges[3u*edge+1u].xyz*bary.y + sc.edges[3u*edge+2u].xyz*bary.z;
            } else if (edge != 0xffffffffu) {
                float radius = sc.materials[s.mat].fx.x;
                const device float4 *v = sc.vertices + 3u * tri;
                float3 e1 = v[1].xyz - v[0].xyz, e2 = v[2].xyz - v[0].xyz;
                float3 sides = float3(length(e2-e1), length(e2), length(e1));
                float3 dist = bary * length(cross(e1,e2)) / max(sides, 1e-30f);
                for (uint k = 0; k < 3; ++k) {
                    float3 nb = sc.edges[3u*edge+k].xyz;
                    if (dist[k] < radius && dot(nb,nb) > 0.0f)
                        n = mix(n, nb, 0.5f - 0.5f * dist[k] / radius);
                }
                n = unit(n);
            }
            s.t = h.distance;
            s.p = o + d * s.t;
            s.front = dot(ng,d) < 0.0f;
            s.ng = s.front ? ng : -ng;
            if (dot(n,s.ng) < 0.0f) n = -n;
            float cv = -dot(n,d);
            s.n = cv < 0.02f ? unit(n - d*(0.02f-cv)) : n;
            return true;
        }
    }
    if (floorT >= maxT) return false;
    s.p = o + d * floorT;
    s.t = floorT;
    s.front = d.z < 0.0f;
    s.n = s.ng = float3(0,0,s.front ? 1 : -1);
    s.mat = sc.cfg->counts.x;
    return true;
}

// What of the light along d passes triangle tri, `distance` from where the ray began.
inline float3 passes(const thread Scene &sc, uint tri, float2 bary_uv, float3 p, float3 d, float distance) {
    const device RawMat &m = sc.materials[as_type<uint>(sc.attrs[tri].n0.w)];
    float alpha = saturate(m.color.w);
    uint cutoff_u8 = (m.images.w >> 8u) & 255u;
    if (m.images.x > 0u && (cutoff_u8 > 0u || m.color.w < 1.0f)) {
        float tex_a = 1.0f;
        if (m.pattern.w < 0.0f) {
            const device float4 *first = sc.edges + 3u * as_type<uint>(sc.attrs[tri].n1.w);
            const device float4 *t = first + uint(-m.pattern.w);
            float3 at = t[0].xyz, s1 = t[1].xyz - at, s2 = t[2].xyz - at;
            if (at.z * t[1].z * t[2].z > 0.0f) {
                float2 uv = (at + s1 * bary_uv.x + s2 * bary_uv.y).xy;
                if (isfinite(uv.x) && isfinite(uv.y)) {
                    ImageInfo im = sc.info[m.images.x - 1u];
                    if (im.width && im.height && im.length) {
                        tex_a = saturate(mat_around4(im, sc.pixels, uint3(0u, im.width, im.height), uv).w);
                    }
                }
            }
        } else {
            float tile = max(m.pattern.w, 1e-3f);
            tex_a = saturate(mat_photo4(sc.info[m.images.x - 1u], sc.pixels, p, float3(0.0f), geometric_normal(sc, tri), tile).w);
        }
        alpha *= tex_a;
    }
    if (cutoff_u8 > 0u) {
        alpha = alpha < float(cutoff_u8) * (1.0f / 255.0f) ? 0.0f : 1.0f;
    }
    float tm = alpha * saturate(m.pbr.z) * (1.0f - saturate(m.pbr.x));
    if (alpha >= 1.0f && tm <= 0.0f) return 0.0f;
    float c = dot(geometric_normal(sc, tri), d);
    float ior = max(1.0001f, m.pbr.w);
    // As on the CPU: leaving a medium with an absorption depth, Fresnel uses
    // the angle outside, so the sun still reaches the bottom of a pond.
    float fr = fresnel_dielectric(abs(c), (c < 0.0f || m.finish.w > 0.0f) ? ior : 1.0f / ior);
    float3 tint = 1.0f;
    if (m.finish.w > 0.0f) {
        if (c >= 0.0f) tint = pow(max(m.color.xyz, 1e-4f), float3(distance / m.finish.w));
    } else if (c < 0.0f) tint = m.color.xyz;
    return (1.0f-alpha) + tint * (tm*(1.0f-fr));
}

// Opaque scenes only need one any-hit query. Otherwise follow consecutive
// hits to account for cutouts and the Fresnel loss through glass.
#ifdef BOB_FUR
#define PAST_FUR(tr) strand_shadow(sc, o, d, maxT, tr)
#else
#define PAST_FUR(tr) tr
#endif
inline float3 visibility(const thread Scene &sc, float3 o, float3 d, float maxT) {
    if (floor_distance(*sc.cfg, o, d, maxT) < maxT) {
        const device RawMat &gm = sc.materials[sc.cfg->counts.x];
        if (gm.color.w >= 1.0f && (gm.pbr.z <= 0.0f || gm.pbr.x >= 1.0f)) return 0.0f;
    }
    if (sc.cfg->counts.w == 0u) return PAST_FUR(1.0f);
    bool opaque = sc.cfg->options.z != 0;
    intersector<triangle_data> isect;
    isect.assume_geometry_type(geometry_type::triangle);
    isect.force_opacity(forced_opacity::opaque);
    isect.accept_any_intersection(opaque);
    float3 tr = 1.0f;
    float lo = 1e-7f;
    // Every query advances beyond the last hit. A ray can meet at most
    // one surface per triangle, even through many layers of cutout glass.
    for (uint i = 0; i < sc.cfg->counts.w && lo < maxT; ++i) {
        auto h = isect.intersect(ray(o, d, lo, maxT), sc.geometry);
        if (h.type == intersection_type::none) return PAST_FUR(tr);
        if (opaque) return 0.0f;
        tr *= passes(sc, h.primitive_id, h.triangle_barycentric_coord, o + d * h.distance, d, h.distance);
        if (max3(tr) < 1e-3f) return 0.0f;
        lo = as_type<float>(as_type<uint>(h.distance) + 1u); // next positive float
    }
    return PAST_FUR(tr);
}
