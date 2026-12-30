// Use the CPU renderer's SAH subdivision and visit the nearer child first.
// xyz are bounds, lo.w is an unmodified 32-bit child tag (not a numeric float).
BOB_DEV float reciprocal(float d) {
    return fabsf(d) > 1.e-30f ? 1.0f/d : copysignf(1.e30f,d);
}
BOB_DEV float box_t(float4 lo, float4 hi, F3 o, F3 inv, float tmin, float tmax) {
    F3 a = (xyz(lo)-o)*inv;
    F3 b = (xyz(hi)-o)*inv;
    F3 near = vmin3(a,b), far = vmax3(a,b);
    float t0 = fmaxf(tmin,max3(near));
    float t1 = fminf(tmax,fminf(far.x,fminf(far.y,far.z)));
    return t0 <= t1 ? t0 : 3.4028234e38f;
}

BOB_DEV bool visible_through(const Scene& sc, u32 tri, F3 d, float t, F3& tr) {
    if (sc.cfg->options.z != 0u) return false;
    const RawMat& m = sc.materials[__float_as_uint(sc.attrs[tri].n0.w)];
    float alpha = saturate(m.color.w);
    float tm = alpha * saturate(m.pbr.z) * (1.0f - saturate(m.pbr.x));
    if (alpha >= 1.0f && tm <= 0.0f) return false;
    float c = dot(geometric_normal(sc, tri), d);
    bool front = c < 0.0f;
    float ior = fmaxf(1.0001f, m.pbr.w);
    float fr = fresnel_dielectric(fabsf(c), (front || m.finish.w > 0.0f) ? ior : 1.0f / ior);
    F3 tint(1.0f);
    if (m.finish.w > 0.0f) {
        if (!front) tint = vpow(vmax(xyz(m.color), 1e-4f), t / m.finish.w);
    } else if (front) {
        tint = xyz(m.color);
    }
    tr *= (1.0f - alpha) + tint * (tm * (1.0f - fr));
    return max3(tr) >= 1.e-3f;
}

// Surface rays need the closest hit. For shadow rays multiply every translucent
// crossing as in Bob's CPU implementation, and stop at the first opaque blocker.
template<bool shadow>
__device__ __attribute__((noinline)) bool walk(const Scene& sc, F3 o, F3 d,
        float tmin, float best, TriHit& hit, F3& tr) {
    if (!sc.cfg->counts.w) return false;
    F3 inv(reciprocal(d.x),reciprocal(d.y),reciprocal(d.z));
    struct Deferred { u32 node; float t; };
    Deferred stack[64];
    unsigned sp = 0;
    u32 node = sc.cfg->options.w;
    bool found = false;
    while (true) {
        while ((node >> 27) == 0) {
            const BvhNode& p = sc.nodes[node];
            float ta = box_t(p.lo,p.hi,o,inv,tmin,best);
            float tb = box_t(p.lo2,p.hi2,o,inv,tmin,best);
            u32 a = __float_as_uint(p.lo.w);
            u32 b = __float_as_uint(p.lo2.w);
            if (fminf(ta,tb) >= best) break;
            if (fmaxf(ta,tb) < best) stack[sp++] = {ta <= tb ? b : a,fmaxf(ta,tb)};
            node = ta <= tb ? a : b;
        }
        unsigned count = node >> 27;
        for (unsigned k = 0; k < count; k++) {
            u32 tri = (node & 0x07ffffffu) + k;
            TriHit h;
            if (hit_tri(sc,tri,o,d,tmin,best,h)) {
                if (shadow) {
                    if (!visible_through(sc,tri,d,h.t,tr)) return true;
                } else {
                    hit = h;
                    best = h.t;
                    found = true;
                }
            }
        }
        Deferred next;
        do {
            if (sp == 0) return found;
            next = stack[--sp];
        } while (next.t >= best);
        node = next.node;
    }
}

BOB_DEV bool closest_hit(const Scene& sc, F3 o, F3 d, float tmin, float tmax, TriHit& hit) {
    F3 ignored;
    return walk<false>(sc,o,d,tmin,tmax,hit,ignored);
}
