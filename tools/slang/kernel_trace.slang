// Bob canonical path-tracing compute kernel (trace_pixels) — Metal MSL + Vulkan SPIR-V.
import shared;
import random;
import brdf_phys;
import bsdf;
import materials;
import lights;
import intersect;
import trace_helpers;

[[vk::binding(0, 0)]]  ConstantBuffer<Config> cfg;
[[vk::binding(1, 0)]]  StructuredBuffer<float4> vertices;
[[vk::binding(2, 0)]]  StructuredBuffer<Attr> attrs;
[[vk::binding(3, 0)]]  StructuredBuffer<float4> edges;
[[vk::binding(4, 0)]]  StructuredBuffer<RawMat> materials;
[[vk::binding(5, 0)]]  StructuredBuffer<Light> lights;
[[vk::binding(6, 0)]]  StructuredBuffer<Emitter> emitters;
[[vk::binding(7, 0)]]  StructuredBuffer<ImageInfo> info;
[[vk::binding(8, 0)]]  StructuredBuffer<float4> pixels;
[[vk::binding(9, 0)]]  RaytracingAccelerationStructure geometry;
[[vk::binding(10, 0)]] RWStructuredBuffer<Output> outputs;
[[vk::binding(11, 0)]] ConstantBuffer<U4Param> job_buf;
[[vk::binding(12, 0)]] RWStructuredBuffer<uint> hitCounts;

struct Branch {
    float3 origin, direction, weight, extinction;
    uint bounce;
};

struct Path {
    float3 o, d, L, beta, tint, extinction, albedo, normal;
    float pdf, blur, travel, seg;
    uint passes, bounce, queued, splits;
    bool guide, opaque, missed;
    Branch split;
};

void path_start(out Path path, float3 o, float3 d) {
    path.o = o; path.d = d;
    path.L = path.extinction = path.albedo = path.normal = float3(0.0f);
    path.beta = path.tint = float3(1.0f);
    path.pdf = path.blur = path.travel = path.seg = 0.0f;
    path.passes = path.bounce = path.queued = path.splits = 0u;
    path.guide = true;
    path.opaque = path.missed = false;
    path.split.origin = float3(0.0f);
    path.split.direction = float3(0.0f);
    path.split.weight = float3(0.0f);
    path.split.extinction = float3(0.0f);
    path.split.bounce = 0u;
}

bool path_hit(Config c, inout Path path, out Hit s) {
    bool found = surface(c, vertices, attrs, edges, materials, geometry,
                         path.o, path.d, 1e30f, s, path.seg + 1e-7f);
    float dist = found ? s.t - path.seg : 1e30f;
    float3 start = path.o + path.d * path.seg;
    if (any(path.extinction != float3(0.0f))) path.beta *= exp(-path.extinction * dist);
    if (c.world.bottom.w > 0.0f) {
        fog(c.world, start, path.d, dist, path.L, path.beta);
        if (max3(path.beta) <= 0.0f) return false;
    }
    if (found && c.world.hdri.w > 0.0f && s.mat == c.counts.x) {
        float2 p = (path.o + path.d * s.t).xy - c.world.hdri.yz;
        float r = length(p) / c.world.hdri.w;
        float k = smoothstep(0.5f, 3.25f, r);
        float3 glow = all(c.world.room.xyz == float3(0.0f))
            ? lerp(float3(0.55f), c.world.horizon.xyz, smoothstep(2.5f, 12.0f, r))
            : sky(c.world, unit(float3(p, 0.0f)));
        path.L += path.beta * glow * ((path.blur > 0.0f ? 0.5f * k : k) * c.world.top.w);
        path.beta *= 1.0f - k;
    }
    float cap = path.bounce >= 2u ? c.params.y : 0.0f;
    bool counted = path.opaque && path.pdf == 0.0f;
    if (!counted) {
        for (uint i = 0u; i < c.counts.y; ++i) {
            Light lt = lights[i];
            if (path.bounce == 0u && lt.le.w == 0.0f) continue;
            float shape;
            float lpdf = hit_light(lt, start, path.d, dist, path.seg, shape);
            if (lpdf > 0.0f) {
                float w = path.pdf > 0.0f ? power_heuristic(path.pdf, lpdf) : 1.0f;
                path.L += limit_energy(path.beta * lt.le.xyz * (shape * w), cap);
            }
        }
    }
    if (!found) {
        if (path.bounce == 0u && c.options.w != 0u) {
            path.missed = true;
            return false;
        }
        float3 skyColor = environment(c.world, path.d, pixels);
        if (c.world.image.x == 0u && c.world.hdri.w > 0.0f && path.blur > 0.0f) skyColor *= 0.5f;
        if (c.world.image.x == 0u || !counted) {
            float w = c.world.image.x > 0u && path.pdf > 0.0f
                ? power_heuristic(path.pdf, env_pdf(c.world, path.d, pixels)) : 1.0f;
            path.L += limit_energy(path.beta * skyColor * w, cap);
        }
        if (path.guide) {
            path.albedo = path.tint * skyColor;
            path.normal = -path.d;
        }
        return false;
    }
    path.travel += dist;
    return true;
}

bool path_shade(Config c, inout Path path, inout Hit s, inout Rng rng) {
    uint nSamples = c.counts.y + uint(c.world.image.x > 0u ? 1u : 0u) + uint(c.counts.z > 0u ? 1u : 0u);
    float cap = path.bounce >= 2u ? c.params.y : 0.0f;
    bool counted = path.opaque && path.pdf == 0.0f;
    RawMat raw = materials[s.mat];
    float3 n = s.n;
    float fp = path.travel * c.params.z * (1.0f + 300.0f * path.blur);
    uint most = c.frame.w;
    PomInfo pom = empty_pom();
    Mat m = material_at(vertices, attrs, edges, info, pixels, raw, s.p, n, s.tri, path.d, fp, path.travel * c.params.z, pom, s.ao);
    m.base *= s.vcol;
    if (path.blur > 0.0f && m.transmission <= 0.0f) {
        m.rough = max(m.rough, path.blur);
        m.cc_a = max(m.cc_a, path.blur * path.blur);
    }
    n = clamp_shading_normal(n, s.ng, -path.d);
    float eps = epsilon_at(s.p);
    uint cutoff_u8 = (raw.images.w >> 8u) & 255u;
    bool discard_hit = cutoff_u8 > 0u
        ? (m.alpha < float(cutoff_u8) * (1.0f / 255.0f))
        : (m.alpha < 1.0f && (m.alpha <= 0.0f || rng.f() >= m.alpha));
    if (discard_hit) {
        if (++path.passes > 64u) return false;
        path.seg = max(s.t + eps, asfloat(asuint(s.t) + 1u));
        return true;
    }
    bool ds = (raw.images.w & 4u) != 0u;
    bool thin_sss = ds && raw.fx.w > 0.0f;
    float contact_ao = 1.0f;
    if (path.bounce == 0u && !m.lam && m.transmission <= 0.1f && !thin_sss && m.alpha >= 0.99f) {
        float phi0 = rng.f() * (2.0f * PI);
        float occ = 0.0f;
        float3 ao_n = unit(lerp(s.ng, n, 0.25f));
        float3 ao_o = s.p + s.ng * max(eps * 2.0f, 0.005f);
        for (uint k = 0u; k < CONTACT_AO_RAYS; ++k) {
            float3 ao_d = contact_ao_ray_dir(ao_n, k, phi0);
            if (dot(ao_d, s.ng) <= 0.04f) continue;
            Hit ao_hit;
            if (surface(c, vertices, attrs, edges, materials, geometry, ao_o, ao_d, CONTACT_AO_RMAX, ao_hit)) {
                occ += contact_ao_falloff(ao_hit.t, CONTACT_AO_RMIN, CONTACT_AO_RMAX);
            }
        }
        contact_ao = contact_ao_resolve(occ, CONTACT_AO_RAYS, CONTACT_AO_STRENGTH);
    }
    float total_ao = s.ao * contact_ao;
    if (total_ao < 0.999f) {
        m.base *= ao_multibounce_jimenez(total_ao, m.base);
    }
    if (raw.fx.z > 0.0f && path.bounce < 2u) {
        float r = clamp(raw.tex.w * 0.5f, 0.005f, 0.2f);
        Hit occlusion;
        if (surface(c, vertices, attrs, edges, materials, geometry, s.p + s.ng * eps, sample_diffuse(n, rng), r, occlusion)) {
            float k = saturate(raw.fx.z * 2.0f * (1.0f - occlusion.t / r));
            m.base *= lerp(float3(1.0f), float3(0.3f, 0.26f, 0.2f), k);
            m.rough = lerp(m.rough, 1.0f, k);
        }
    }
    bool mirror = m.rough < 0.15f && (m.transmission > 0.5f || m.metallic > 0.5f || max3(m.base) < 0.03f);
    if (path.guide && (!mirror || path.bounce >= 3u)) {
        path.albedo = path.tint * m.base;
        path.normal = n;
        path.guide = false;
    }
    if (max3(m.emit) > 0.0f && (s.front || ds) && !counted) {
        float w = 1.0f;
        if (path.pdf > 0.0f && c.params.w > 0.0f) {
            float dt = s.t;
            float lpdf = lum(raw.emission.xyz) * dt * dt / (c.params.w * max(-dot(s.ng, path.d), 1e-9f));
            w = power_heuristic(path.pdf, lpdf);
        }
        path.L += limit_energy(path.beta * m.emit * w, cap);
    }
    if (path.bounce >= most) return false;
    path.passes = 0u;
    path.seg = 0.0f;
    float3 wo = -path.d;
    if (m.transmission > 0.0f && rng.f() < m.transmission * (1.0f - m.metallic)) {
        bool smooth_d = m.rough <= 0.03f;
        float a = m.rough * m.rough;
        float eta = s.front ? m.ior : 1.0f / m.ior;
        float k = 1.0f / eta;
        float3 h = smooth_d ? n : dielectric_normal(n, wo, a, rng);
        float3 reflected = float3(0.0f), transmitted = float3(0.0f);
        bool refl = false;
        for (uint tries = 0u; tries < 8u; ++tries) {
            float ci = dot(wo, h);
            float fr = fresnel_dielectric(max(ci, 0.0f), eta);
            float c2 = 1.0f - k * k * (1.0f - ci * ci);
            reflected = unit(h * (2.0f * ci) - wo);
            transmitted = unit(path.d * k + h * (k * ci - sqrt(max(0.0f, c2))));
            if (!path.opaque && smooth_d && path.splits < 3u && fr > 0.0f && fr < 1.0f &&
                c2 >= 0.0f && dot(reflected, s.ng) > 0.0f && dot(transmitted, s.ng) < 0.0f) {
                ++path.queued;
                path.split.origin = s.p + reflected * eps;
                path.split.direction = reflected;
                path.split.weight = path.beta * fr;
                path.split.extinction = path.extinction;
                path.split.bounce = path.bounce + 1u;
                ++path.splits;
                path.beta *= (1.0f - fr);
                break;
            }
            refl = c2 < 0.0f || rng.f() < fr;
            float3 wi = refl ? reflected : transmitted;
            if (refl == (dot(wi, s.ng) > 0.0f) &&
                (smooth_d || rng.f() < smith_g1(abs(dot(wi, n)), a))) break;
            if (!smooth_d) h = dielectric_normal(n, wo, a, rng);
        }
        if (refl) {
            if (dot(reflected, s.ng) <= 0.0f) return false;
            path.d = reflected;
        } else {
            if (dot(transmitted, s.ng) >= 0.0f) return false;
            path.beta *= k * k;
            path.extinction = float3(0.0f);
            if (s.front) {
                if (raw.finish.w > 0.0f) path.extinction = -log(max(raw.color.xyz, float3(1e-4f))) / raw.finish.w;
                else path.beta *= m.base;
                path.tint *= m.base;
            }
            path.d = transmitted;
        }
        path.o = s.p + path.d * eps;
        path.pdf = 0.0f;
        ++path.bounce;
        return true;
    }

    if (path.guide) path.tint *= lerp(float3(m.f0), m.base, m.metallic);
    float trans_w = 0.0f;
    float3 trans_tint = float3(0.0f);
    if (thin_sss) {
        trans_w = clamp(raw.fx.w, 0.0f, 0.5f) * (1.0f - m.metallic);
        trans_tint = max3(raw.sssColor.xyz) > 0.0f
            ? raw.sssColor.xyz * s.ao
            : float3(min(m.base.x * 1.15f, 1.0f), min(m.base.y * 1.10f, 1.0f), m.base.z * 0.70f);
        m.base *= 1.0f - trans_w;
    } else if (raw.fx.w > 0.0f && s.front && max3(raw.sssRadius.xyz) > path.travel * c.params.z * 4.0f) {
        if (!scatter(c, vertices, attrs, edges, materials, geometry, raw, m, s, n, wo, path.beta, rng)) return false;
        if (m.lam) pom.img = 0u;
    }
    float3 probs = lobe_probs(m, dot(n, wo));
    float3 po = s.p + s.ng * epsilon_at(s.p);
    float3 po_back = s.p - s.ng * epsilon_at(s.p);
    uint picks = 0u, from = 0u;
    float guessed = 0.0f, passed = 0.0f, mark = 0.0f;
    bool turns = false;
    if (c.counts.y > 4u) {
        picks = path.bounce == 0u ? 2u : 1u;
        turns = path.bounce > 0u && nSamples == c.counts.y + 2u;
        nSamples = nSamples - c.counts.y + picks - (turns ? 1u : 0u);
        for (uint i = 0u; i < c.counts.y; ++i) guessed += light_share(lights[i], m, s.p, n, wo);
        mark = rng.f();
    }
    for (uint i = 0u; i < nSamples; ++i) {
        uint j = i;
        float many = 1.0f;
        if (i < picks) {
            float want = (float(i) + mark) / float(picks) * guessed, share = 0.0f;
            for (; from < c.counts.y; ++from) {
                share = light_share(lights[from], m, s.p, n, wo);
                if (passed + share > want) break;
                passed += share;
            }
            if (from == c.counts.y) continue;
            j = from;
            many = guessed / (share * float(picks));
        } else if (picks > 0u) {
            j = i - picks + c.counts.y;
            if (turns) {
                j += (rng.f() < 0.5f) ? 1u : 0u;
                many = 2.0f;
            }
        }
        float3 way;
        float dist;
        float3 light = path.beta * direct_sample(c, vertices, attrs, edges, materials, lights, emitters, info, pixels,
                                                 m, s.p, n, s.ng, wo, probs, trans_w, trans_tint, rng, j, way, dist);
        if (max3(light) <= 0.0f) continue;
        light *= visibility(c, vertices, attrs, edges, materials, info, pixels, geometry,
                            dot(way, s.ng) < 0.0f ? po_back : po, way, dist);
        if (pom.img > 0u && dot(way, s.ng) > 0.0f) {
            light *= pom_shadow(pom, info[pom.img - 1u], pixels, way);
        }
        if (max3(light) > 0.0f) path.L += limit_energy(light, path.bounce >= 1u ? c.params.y : 0.0f) * many;
    }

    if (trans_w > 0.0f) {
        if (rng.f() < trans_w) {
            float2 u = rng.pair();
            path.blur = 0.6f;
            path.beta *= trans_tint;
            path.pdf = 0.0f;
            path.opaque = true;
            path.o = po_back;
            path.d = cosine_sample(-s.ng, u.x, u.y);
            if (++path.bounce > 3u) {
                float q = clamp(max3(path.beta), 0.05f, 0.95f);
                if (rng.f() > q) return false;
                path.beta /= q;
            }
            path.beta = limit_energy(path.beta, 20.0f);
            return true;
        }
        path.beta /= 1.0f - trans_w;
    }
    float r = rng.f();
    float2 u = rng.pair();
    float3 wi;
    if (r < probs.x) {
        path.blur = 0.6f;
        wi = cosine_sample(n, u.x, u.y);
    } else {
        wi = sample_specular(m, n, wo, r >= probs.x + probs.y, u.x, u.y);
    }
    if (dot(wi, s.ng) <= 0.0f) return false;
    path.pdf = pdf_opaque(m, n, wo, wi, probs);
    if (path.pdf <= 1e-12f) return false;
    path.beta *= eval_opaque(m, n, wo, wi) / path.pdf;
    path.opaque = true;
    path.o = po;
    path.d = wi;
    if (++path.bounce > 3u) {
        float q = clamp(max3(path.beta), 0.05f, 0.95f);
        if (rng.f() > q) return false;
        path.beta /= q;
    }
    path.beta = limit_energy(path.beta, 20.0f);
    return true;
}

void path_turn(inout Path path, Branch branch) {
    --path.queued;
    path.o = branch.origin;
    path.d = branch.direction;
    path.beta = branch.weight;
    path.extinction = branch.extinction;
    path.bounce = branch.bounce;
    path.pdf = path.blur = path.seg = 0.0f;
    path.passes = 0u;
    path.opaque = path.guide = false;
}

void trace_path(Config c, inout Path path, inout Rng rng) {
    Branch pending[3];
    for (;;) {
        uint queued = path.queued;
        Hit s;
        bool more = path_hit(c, path, s) && path_shade(c, path, s, rng);
        if (path.queued > queued) pending[queued] = path.split;
        if (more) continue;
        if (path.queued == 0u) return;
        path_turn(path, pending[path.queued - 1u]);
    }
}

void camera_ray(Config c, uint2 xy, float aspect, inout Rng rng, out Path path) {
    float2 uv = (float2(xy) + rng.pair()) / float2(c.frame.xy) * 2.0f - 1.0f;
    float3 delta = c.right.xyz * (uv.x * aspect) - c.up.xyz * uv.y;
    float3 o = c.pos.xyz;
    float3 d = c.forward.xyz;
    if (c.forward.w > 0.0f) {
        o += delta * c.forward.w;
    } else {
        d = unit(d + delta * c.pos.w);
        if (c.right.w > 0.0f) {
            float3 focus = o + d * (c.up.w / dot(d, c.forward.xyz));
            float radius = c.right.w * 0.5f * sqrt(rng.f());
            float angle = 2.0f * PI * rng.f();
            o += radius * (c.right.xyz * cos(angle) + c.up.xyz * sin(angle));
            d = unit(focus - o);
        }
    }
    path_start(path, o, d);
}

void add_sample(Path path, inout Output sum, inout uint hits) {
    if (path.missed) return;
    ++hits;
    float3 c = path.L, albedo = path.albedo, normal = path.normal;
    if (!all(isfinite(c))) c = float3(0.0f);
    if (!all(isfinite(albedo))) albedo = float3(0.0f);
    if (!all(isfinite(normal))) normal = float3(0.0f);
    sum.color.xyz += c;
    sum.squares.xyz += float3(dot(c, c), dot(albedo, albedo), dot(normal, normal));
    sum.albedo.xyz += albedo;
    sum.normal.xyz += normal;
}

[shader("compute")]
[numthreads(8, 8, 1)]
void trace_pixels(uint3 tid3 : SV_DispatchThreadID) {
    Config c = cfg;
    uint4 job = job_buf.val;
    uint2 xy = tid3.xy + job.zw;
    if (any(xy >= c.frame.xy)) return;
    uint id = xy.y * c.frame.x + xy.x;
    Output sum;
    if (job.x != 0u) {
        sum = outputs[id];
    } else {
        sum.color = float4(0.0f); sum.albedo = float4(0.0f);
        sum.normal = float4(0.0f); sum.squares = float4(0.0f);
    }
    uint hits = job.x;
    if (c.options.w != 0u && job.x != 0u) hits = hitCounts[id];
    Rng rng;
    rng.init(c.options.xy, id, job.x, uint2(asuint(sum.albedo.w), asuint(sum.normal.w)));
    float aspect = float(c.frame.x) / float(c.frame.y);
    Path path;
    for (uint s = job.x; s < job.x + job.y; ++s) {
        rng.start(s);
        camera_ray(c, xy, aspect, rng, path);
        trace_path(c, path, rng);
        add_sample(path, sum, hits);
    }
    if (job.x + job.y == c.frame.z) {
        sum.albedo.w = 1.0f / float(max(hits, 1u));
        sum.normal.w = float(hits);
    } else {
        if (c.options.w != 0u) hitCounts[id] = hits;
        sum.albedo.w = asfloat(uint(rng.state));
        sum.normal.w = asfloat(uint(rng.state >> 32u));
    }
    outputs[id] = sum;
}
