// gfx1030 Ray Accelerator: one instruction tests four boxes OR one triangle.
// The descriptor selects sorted children and six ULPs of box expansion.
using RtResult = u32 __attribute__((ext_vector_type(4)));
BOB_DEV RtResult intersect_rt(u64 address, float limit, F3 o, F3 d, F3 inv) {
    auto result = __builtin_amdgcn_image_bvh_intersect_ray_l(address,limit,
        {o.x,o.y,o.z,0.f}, {d.x,d.y,d.z,0.f}, {inv.x,inv.y,inv.z,0.f},
        {0u,0x83000000u,0xffffffffu,0x810003ffu});
    return __builtin_bit_cast(RtResult,result);
}

template<bool shadow>
BOB_DEV bool walk(const Scene& sc, F3 o, F3 d,
        float tmin, float best, TriHit& hit, F3& tr) {
    if (!sc.cfg->counts.w) return false;
    const u64 boxes = u64(sc.nodes) >> 3;
    const u64 triangles = u64(sc.vertices) >> 3;
    const F3 inv(reciprocal(d.x),reciprocal(d.y),reciprocal(d.z));
    u32 stack[96];
    unsigned sp = 0;
    u32 node = sc.cfg->options.w;
    bool found = false;
    while (true) {
        while ((node & 7u) == 5u) {
            RtResult next = intersect_rt(boxes + node,best,o,d,inv);
            if (next.w != ~0u) stack[sp++] = next.w;
            if (next.z != ~0u) stack[sp++] = next.z;
            if (next.y != ~0u) stack[sp++] = next.y;
            node = next.x;
        }
        if (node != ~0u) {
            u32 first = (node >> 3) & 0x01ffffffu;
            for (u32 k = 0; k <= (node >> 28); ++k) {
                u32 tri = first + k;
                RtResult r = intersect_rt(triangles + (tri<<3),best,o,d,inv);
                // Signed determinant, both faces. Misses have invalid t.
                float rcp = 1.f / __uint_as_float(r.y);
                float t = __uint_as_float(r.x) * rcp;
                if (t > tmin && t < best) {
                    if (shadow) {
                        if (!visible_through(sc,tri,d,t,tr)) return true;
                    } else {
                        hit = {t,tri,__uint_as_float(r.z)*rcp,__uint_as_float(r.w)*rcp};
                        best = t;
                        found = true;
                    }
                }
            }
        }
        if (sp == 0) return found;
        node = stack[--sp];
    }
}
