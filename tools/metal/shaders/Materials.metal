// Port of Bob's material evaluator (src/render.rt). Pattern numbers match src/mesh.rt.
enum PatternKind : uint {
    SH_CHECKER = 1, SH_NOISE, SH_MARBLE, SH_WOOD, SH_GRADIENT, SH_BRICK,
    SH_VORONOI, SH_WAVE, SH_STRIPES, SH_ALPINE, SH_WINDOWS, SH_RIPPLE
};

// Bob hashes signed lattice coordinates with wrapping 64-bit arithmetic.
// Keep all 64 bits until the final step so that CPU and GPU agree on each cell.
constant ulong3 HASH_STRIDE = ulong3(73856093ul, 19349663ul, 83492791ul);

inline uint mat_bits(ulong h) {
    h = (h ^ (h >> 33)) * 0xff51afd7ed558ccdul;
    h = (h ^ (h >> 33)) * 0xc4ceb9fe1a85ec53ul;
    return uint(h ^ (h >> 33)) & 0xFFFFFFu;
}

inline float mat_fraction(uint bits) { return float(bits & 0xFFFFFFu) * 0x1p-24f; }

inline float mat_mix(ulong h) { return float(mat_bits(h)) * 0x1p-24f; }

inline ulong mat_key(long x, long y, long z) {
    ulong3 h = ulong3(x, y, z) * HASH_STRIDE;
    return h.x ^ h.y ^ h.z;
}

inline float mat_hash(long x, long y, long z) {
    return mat_mix(mat_key(x, y, z));
}

// Cubically interpolated value noise. xyz are the gradient and w is the value.
template<bool ripple = false, bool projected = false>
inline float4 mat_noise(float3 p, constant Lattice *base = nullptr, float2 anchor = float2(0)) {
    long3 origin = 0;
    if (base) {
        float3 hi = base->cell.xyz, lo = base->offset.xyz;
        if (ripple || projected) {
            // Scale the anchor by the octave frequency and its rounding error.
            hi.xy = rint(anchor * base->cell.w);
            lo.xy = fma(anchor, float2(base->cell.w), -hi.xy) + anchor * base->offset.w;
            hi.xy = clamp(hi.xy, -4.6e18f, 4.6e18f);
        }
        origin = long3(hi);
        if (projected) {
            origin += long3(long2(base->cell.xy), 0);
            lo.xy += base->offset.xy;
        } else if (!ripple) {
            // Fibre and pore offsets are already whole cells.
            origin += long3(long2(clamp(anchor, -4.6e18f, 4.6e18f)), 0);
        }
        p += lo;
    }
    float3 cell = floor(p);
    ulong3 c = ulong3(origin) + ulong3(long3(clamp(cell, -4.6e18f, 4.6e18f)));
    float3 t = p - cell;
    float3 f = t*t*(3.0f - 2.0f*t);
    // Adjacent corners differ by one stride in wrapping arithmetic.
    ulong3 lo = c * HASH_STRIDE, hi = lo + HASH_STRIDE;
    float v000 = mat_mix(lo.x ^ lo.y ^ lo.z);
    float v100 = mat_mix(hi.x ^ lo.y ^ lo.z);
    float v010 = mat_mix(lo.x ^ hi.y ^ lo.z);
    float v110 = mat_mix(hi.x ^ hi.y ^ lo.z);
    float v001 = mat_mix(lo.x ^ lo.y ^ hi.z);
    float v101 = mat_mix(hi.x ^ lo.y ^ hi.z);
    float v011 = mat_mix(lo.x ^ hi.y ^ hi.z);
    float v111 = mat_mix(hi.x ^ hi.y ^ hi.z);
    float3 k = float3(v100, v010, v001) - v000;
    float xy = v110 - v010 - k.x;
    float yz = v011 - v001 - k.y;
    float zx = v101 - v001 - k.x;
    float xyz = v111 - v011 - v101 + v001 - xy;
    float value = v000 + dot(k, f) + xy*f.x*f.y + yz*f.y*f.z + zx*f.z*f.x + xyz*f.x*f.y*f.z;
    float3 grad = k + float3(xy*f.y + zx*f.z, xy*f.x + yz*f.z, yz*f.y + zx*f.x)
                    + xyz*f.yzx*f.zxy;
    return float4(6.0f*t*(1.0f-t)*grad, value);
}

template<bool ripple = false, bool projected = false>
inline float4 mat_fbm(float3 q, uint octaves, constant Lattice *base = nullptr,
                      float fp = 0.0f, float2 anchor = float2(0)) {
    float4 result = 0.0f;
    float amplitude = 0.5f, frequency = 1.0f;
    for (uint i = 0; i < octaves; ++i) {
        float4 noise = frequency * fp > 2.0f ? float4(0, 0, 0, 0.5f)
                                            : mat_noise<ripple, projected>(q, base ? base + i : nullptr, anchor);
        result.xyz += noise.xyz * (frequency * amplitude);
        result.w += noise.w * amplitude;
        q = q * 2.03f + float3(1.7f, 9.2f, 3.1f);
        amplitude *= 0.5f;
        frequency *= 2.03f;
    }
    return result / (1.0f - 2.0f * amplitude);
}

// xyz are the three bump samples, w is the surface sample.
template<bool bump>
inline float4 mat_voronoi(float3 p, long3 origin, float step = 0.0f) {
    float3 cell = clamp(floor(p), -4.6e18f, 4.6e18f);
    float3 local = p - cell;
    float3 offset = (p + step) - p;
    float4 best2 = 1.0f;
    // Step the three hash products along each axis instead of multiplying at every cell.
    ulong3 first = ulong3(long3(cell)) + ulong3(origin) - 1ul;
    ulong3 hx = HASH_STRIDE * first.x, hy = HASH_STRIDE * first.y, hz = HASH_STRIDE * first.z;
    hx.z += 7ul * HASH_STRIDE.z;
    hy.z += 13ul * HASH_STRIDE.z;
    for (int x = -1; x <= 1; ++x, hx += HASH_STRIDE) {
        ulong3 b = hy;
        for (int y = -1; y <= 1; ++y, b += HASH_STRIDE) {
            ulong3 c = hz;
            for (int z = -1; z <= 1; ++z, c += HASH_STRIDE) {
                float3 jitter = float3(mat_mix(hx.x ^ b.y ^ c.z),
                    mat_mix(b.x ^ c.y ^ hx.z), mat_mix(c.x ^ hx.y ^ b.z));
                float3 d = (float3(x, y, z) - local) + jitter;
                best2.w = min(best2.w, dot(d, d));
                if (bump) {
                    float3 next = d - offset;
                    float3 dx = float3(next.x, d.yz);
                    float3 dy = float3(d.x, next.y, d.z);
                    float3 dz = float3(d.xy, next.z);
                    best2.xyz = min(best2.xyz, float3(dot(dx, dx), dot(dy, dy), dot(dz, dz)));
                }
            }
        }
    }
    return sqrt(best2);
}

inline bool mat_mortar(float3 q) {
    float offset = fract(floor(q.z) * 0.5f);
    float2 tile = fract(q.xy * 0.5f + offset);
    return tile.x < 0.06f || fract(q.z) < 0.12f || (tile.y < 0.06f && abs(q.y) > 1e-9f);
}

inline float mat_latewood(float f, long origin) {
    float ring = fract(f);
    return ring*ring*ring * (1.0f - smoothstep(0.9f, 1.0f, ring))
        * (0.4f + 0.6f*mat_hash(long(floor(f)) + origin, 5, 9));
}

template<bool projected>
inline float mat_wood(float3 q, constant Ground *ground, float fp, float2 whole = float2(0)) {
    constant Lattice *base = ground ? ground->pattern : nullptr;
    float2 v(q.y + 3.7f, q.z*1.6f + 2.3f);
    float r = length(v);
    long origin = ground ? as_type<long>(base[6].cell.xy) : 0L;
    if (projected && ground->rings.y != 0.0f) {
        // Recover the fractional radius from the difference of squared lengths.
        float4 axis = base[7].offset;
        float2 hi = float2(axis.x + whole.y, axis.z);
        // Preserve whole cells lost when the camera and projected row are added.
        float row = hi.x - axis.x;
        v.x += (axis.x - (hi.x - row)) + (whole.y - row);
        v += float2(axis.y, axis.w);
        float radius = length(hi + v);
        float n = floor(radius + 0.5f);
        float a = max(abs(hi.x), abs(hi.y)), b = min(abs(hi.x), abs(hi.y));
        float bb = b*b;
        float sum = a+n;
        float diff = fma(a-n, sum, bb) + fma(b,b,-bb) + (a-n)*(a-(sum-n));
        r = (diff + dot(v, 2.0f*hi + v)) / max(radius + n, 1e-20f);
        origin = long(clamp(n*8.0f, 0.0f, 4.6e18f));
    } else if (projected) {
        float2 axis = base[7].offset.xy;
        float centre = axis.x + whole.y;
        v.x += axis.y;
        float y = centre + v.x;
        float side = y < 0.0f ? -1.0f : 1.0f;
        r = side*v.x + v.y*v.y / (length(float2(y,v.y)) + abs(y));
        float2 rings = float2(axis.x, whole.y) * (side*8.0f);
        long2 index = long2(clamp(rings, -4.6e18f, 4.6e18f));
        origin = index.x + index.y;
    } else if (ground && ground->rings.z > 0.0f) {
        // Difference of squared radii keeps narrow rings visible far from the axis.
        float4 a = ground->rings;
        r = a.w + dot(v, 2.0f*a.xy + v) / (length(a.xy + v) + a.z);
    }
    float grain = fp*0.7f > 2.0f ? 0.5f
        : mat_fbm<false, projected>(q*float3(0.35f, 0.7f, 0.7f), 3, base, fp*0.7f, whole*float2(0.5f, 1)).w;
    float late = mat_latewood(8.0f*(r + 0.8f*grain), origin);
    if (fp > 0.08f) return 0.75f*late + 0.16f;  // the mean of the fibres
    float fibre = 0.6f*mat_noise(q*float3(0.8f, 24.0f, 24.0f), base ? base+3 : nullptr, whole*float2(0.8f, 24)).w
        + 0.4f*mat_noise(q*float3(2.0f, 80.0f, 80.0f), base ? base+4 : nullptr, whole*float2(2, 80)).w;
    float pore = mat_noise(q*float3(7.0f, 130.0f, 130.0f), base ? base+5 : nullptr, whole*float2(7, 130)).w;
    return saturate(0.75f*late + 0.55f*(fibre - 0.25f) + 0.3f*smoothstep(0.7f, 0.85f, pore));
}

inline float mat_pattern(uint kind, float3 q, constant Ground *ground = nullptr, float fp = 0.0f) {
    constant Lattice *base = ground ? ground->pattern : nullptr;
    switch (kind) {
        case SH_CHECKER: {
            float3 cell = floor(q);
            return 2.0f * fract(0.5f * (cell.x + cell.y + cell.z));
        }
        case SH_MARBLE: {
            float phase = q.x*0.6f + q.z*0.4f + 6.0f*mat_fbm(q*0.8f, 6, base, fp*0.8f).w;
            if (ground) phase += ground->phase.x;
            float v = 1.0f - abs(sin(phase));
            float v2 = v*v;
            return 0.85f*v2*v2*v2 + 0.15f*mat_fbm(q*3.0f, 3, base ? base+6 : nullptr, fp*3.0f).w;
        }
        case SH_WOOD: return mat_wood<false>(q, ground, fp);
        case SH_WAVE: return 0.5f + 0.5f*sin(2.0f*(q.x + (ground ? ground->phase.x : 0.0f)
                                                 + mat_fbm(q*0.5f, 3, base, fp*0.5f).w));
        case SH_STRIPES: return 2.0f * fract(floor(q.z) * 0.5f);
        default: return 0.0f;
    }
}

// Staggered floorboards, or for a negative width long boards glued side by side. Return per-board tone
// the fraction covered by a joint and the grain shift.
inline float4 mat_planks(thread float3 &p, float width, float fp, constant Ground *ground, bool split, float4 view) {
    bool glued = width < 0.0f;
    float w = abs(width), len = w * (glued ? 1e4f : 7.0f);
    long2 base = ground ? long2(ground->boards.cell.xy) : long2(0);
    float2 uv;
    if (split) {
        float4 inv = ground->pattern[7].cell;
        float2 whole = clamp(rint(view.xy * inv.xy), -4.6e18f, 4.6e18f);
        base.x += long(whole.x);
        base.y += long(whole.y);
        uv = fma(view.xy, inv.xy, -whole) + view.xy*inv.zw + view.zw*inv.xy;
    } else {
        uv = p.xy / float2(len, w);
    }
    if (ground) uv += ground->boards.offset.xy;
    long row = base.y + long(floor(uv.y));
    float u = uv.x + mat_hash(row, 3, 11);
    uint bits = mat_bits(mat_key(base.x + long(floor(u)), row, 5));
    float h = mat_fraction(bits);
    float fy = fract(uv.y)*w, fx = fract(u)*(len);
    float edge = min(min(fy, w - fy), min(fx, len - fx));
    float shift = mat_fraction(7u*bits) * 4.0f;
    p = fma(float3(h, shift, h), float3(40, 1, 1), p);
    float gap = 1.0f - smoothstep(0.0008f, 0.0009f + fp, edge);
    float2 board = glued ? float2(0.88f + 0.24f*h, 0.25f*gap) : float2(0.8f + 0.35f*h, gap);
    return float4(board, h, shift);
}

// Another number from 0 to 1 out of the one that mat_hash gave: again() in render.rt.
inline float mat_again(float x) { return fract(x * 61.0f); }

// Bricks at q in pattern space, each with its own tone and a little askew: brick() in render.rt.
inline void mat_brick(const device RawMat &m, float3 q, long3 origin, float s, float v, float far,
                      thread float3 &base, thread float3 &lean) {
    float row = floor(q.z);
    float a = mat_hash(long(floor((q.x + row)*0.5f)) + (origin.x + origin.z)/2,
                       long(floor((q.y + row)*0.5f)) + (origin.y + origin.z)/2, long(row) + origin.z);
    float b = mat_again(a), near = 1.0f - far;
    float k = s >= 1.0f ? 0.5f + v : b > 0.95f ? 0.7f : 0.86f + 0.24f*a;
    s = min(s + 0.12f*b, 1.0f);
    base = mix(m.color.xyz, m.secondary.xyz, s*near + 0.2f*far) * (k*near + far);
    lean = float3(a - 0.5f, b - 0.5f, a - b) * (near*0.05f);
}

// Patches, rain streaks from the top and dirt at the foot of a wall: grime() in render.rt.
inline float mat_grime(float3 p, float up, float down, float3 n, float k) {
    float v = mat_noise(p*0.4f).w - 0.5f, t = -0.6f*v;
    if (abs(n.z) < 0.5f) {
        float s = smoothstep(0.45f, 0.9f, mat_noise(p*float3(3.0f, 3.0f, 0.15f)).w);
        t += 0.55f*s*(0.25f + 1.0f/(1.0f + down*down)) + 0.4f*(1.0f - smoothstep(0.0f, 1.5f, up + 2.0f*v));
    }
    return 1.0f - k*t;
}

// Whether o lies in the pane `half_` of floor `fl`: open() in render.rt.
inline bool mat_open(float2 o, float fl, float half_) {
    float up = o.y - fl;
    return abs(o.x*2.0f - half_ - 0.5f) < 0.47f && up < 1.0f && up > (fl > 0.0f ? 0.3f : 0.05f);
}

// What a ray meets in the room behind the glass: its colour by day and its light: inside() in render.rt.
inline float2 mat_inside(float2 o, float2 e, float wide, float bay, float r, float grain) {
    bool up = e.y > 0.0f;
    float tu = ((e.x > 0.0f ? wide : 0.0f) - o.x) / e.x, tv = ((up ? 0.96f : 0.1f) - o.y) / e.y;
    float t = min(min(tu, tv), 1.0f + 1.5f*r), shade = 0.45f + 0.35f*r;
    if (t == tv) {
        shade = up ? 0.75f : 0.2f;
        if (up && max(abs(fract((o.x + e.x*t)*bay*2.0f) - 0.5f)*3.0f, abs(fract(t*1.6f) - 0.5f)) < 0.36f) shade = 5.0f;
    }
    float deep = 0.25f + 0.4f*grain;
    float k = mat_again(floor((o.x + e.x*deep)*bay*5.0f)*0.0137f + r);
    if (t > deep && o.y + e.y*deep < 0.13f + 0.25f*k*k) {
        t = deep;
        shade = 0.1f + 0.4f*mat_again(k);
    }
    return float2(min(shade, 1.0f)*0.4f/(1.0f + 4.0f*t*t), shade*(0.4f + 0.8f*max(o.y + e.y*t, 0.0f)));
}

// A wall of windows with rooms behind them, on the wall colour in out.base: windows() in render.rt.
// Sets colour and light, and gives how much of it is glass.
inline float mat_windows(const device RawMat &m, float3 p, float3 n, float3 d, float fp,
                         thread Mat &out, thread float3 &lean) {
    bool side = abs(n.x) > abs(n.y);
    float scale = m.secondary.w, bay = m.pattern.y > 0.0f ? m.pattern.y : 1.0f;
    float deep = max(-dot(d, n), 0.05f);
    float2 o = float2((side ? p.y : p.x)/bay, p.z + m.tex.w)*scale;
    float2 e = float2((side ? d.y : d.x)/bay, d.z)/deep + 1e-9f;
    float fl = floor(o.y), half_ = floor(o.x*2.0f);
    bool hole = mat_open(o, fl, half_);
    o += e*0.03f;
    float gl = hole && mat_open(o, fl, half_) ? 1.0f : 0.0f;
    bool negative = (side ? n.x : n.y) < 0.0f;
    long f = negative ? m.windowFaces.x : m.windowFaces.y;
    float lit = m.emission.w > 0.0f ? m.emission.w : 0.5f;
    // Keep floor(1 + 5*hash) and fract(61*hash) exact or entire offices change.
    uint seed = mat_bits(mat_key(long(fl), f, 7));
    float wide = float(1u + ((5u*seed) >> 24)), g = floor(o.x/wide);
    uint office = mat_bits(mat_key(long(g), long(fl), f));
    float r = mat_fraction(61u*office), grain = mat_fraction(61u*61u*office);
    float bright = mat_fraction(office) < lit || mat_fraction(61u*seed) < m.detail.w ? 0.2f + 0.8f*r*r : 0.0f;
    float h = mat_hash(long(half_), long(fl), f);
    float x = (h - 0.5f)*0.016f + (o.x*2.0f - half_ - 0.5f)*0.006f;
    o -= float2(g*wide, fl);
    float2 seen = fl > 0.0f && 1.0f - o.y < 0.68f*r + 0.45f*h - 0.54f ? float2(0.45f, 0.35f) : mat_inside(o, e, wide, bay, r, grain);
    float a = smoothstep(0.05f, 0.7f, fp);
    gl *= 1.0f - a;
    float light = bright*(seen.y*gl + 0.37f*a), c = seen.x*gl + 0.05f*a;
    gl += 0.64f*a;
    float t = float(negative ? m.maps.w & 65535u : m.maps.w >> 16)*(0.4f/65535.0f) + 0.5f*grain;
    out.base = out.base*((1.0f - gl)*(hole ? 0.5f : 1.0f)) + m.secondary.xyz*(c*5.0f);
    out.emit = m.emission.xyz*float3(1.0f - 0.18f*t, 0.72f + 0.2f*t, 0.45f + 0.55f*t)*light;
    lean = float3(x, x, (mat_again(h) - 0.5f)*0.016f)*gl;
    return gl;
}

// What the bytes of a colour are in linear light, as tones() in uv.rt has it.
constant float mat_srgb[256] = {
    0.0f, 0.000303526984f, 0.000607053967f, 0.000910580951f, 0.00121410793f, 0.00151763492f, 0.0018211619f,
    0.00212468888f, 0.00242821587f, 0.00273174285f, 0.00303526984f, 0.00334653576f, 0.00367650732f, 0.00402471702f,
    0.00439144204f, 0.00477695348f, 0.0051815167f, 0.00560539162f, 0.00604883302f, 0.00651209079f, 0.00699541019f,
    0.00749903204f, 0.00802319299f, 0.00856812562f, 0.0091340587f, 0.00972121732f, 0.010329823f, 0.010960094f,
    0.0116122452f, 0.0122864884f, 0.0129830323f, 0.013702083f, 0.0144438436f, 0.0152085144f, 0.0159962934f,
    0.0168073758f, 0.0176419545f, 0.0185002201f, 0.019382361f, 0.0202885631f, 0.0212190104f, 0.0221738848f,
    0.0231533662f, 0.0241576324f, 0.0251868596f, 0.0262412219f, 0.0273208916f, 0.0284260395f, 0.0295568344f,
    0.0307134437f, 0.0318960331f, 0.0331047666f, 0.0343398068f, 0.0356013149f, 0.0368894504f, 0.0382043716f,
    0.0395462353f, 0.0409151969f, 0.0423114106f, 0.0437350293f, 0.0451862044f, 0.0466650863f, 0.0481718242f,
    0.049706566f, 0.0512694584f, 0.052860647f, 0.0544802764f, 0.05612849f, 0.0578054302f, 0.0595112382f,
    0.0612460542f, 0.0630100177f, 0.0648032667f, 0.0666259386f, 0.0684781698f, 0.0703600957f, 0.0722718507f,
    0.0742135684f, 0.0761853815f, 0.0781874218f, 0.0802198203f, 0.0822827071f, 0.0843762115f, 0.086500462f,
    0.0886555863f, 0.0908417112f, 0.0930589628f, 0.0953074666f, 0.0975873471f, 0.0998987282f, 0.102241733f,
    0.104616484f, 0.107023103f, 0.109461711f, 0.111932428f, 0.114435374f, 0.116970668f, 0.119538428f, 0.122138772f,
    0.124771818f, 0.12743768f, 0.130136477f, 0.132868322f, 0.13563333f, 0.138431615f, 0.141263291f, 0.144128471f,
    0.147027266f, 0.14995979f, 0.152926152f, 0.155926464f, 0.158960835f, 0.162029376f, 0.165132195f, 0.1682694f,
    0.171441101f, 0.174647404f, 0.177888416f, 0.181164244f, 0.184474995f, 0.187820772f, 0.191201683f, 0.19461783f,
    0.19806932f, 0.201556254f, 0.205078736f, 0.20863687f, 0.212230757f, 0.2158605f, 0.2195262f, 0.223227957f,
    0.226965874f, 0.230740049f, 0.234550582f, 0.238397574f, 0.242281122f, 0.246201327f, 0.250158285f, 0.254152094f,
    0.258182853f, 0.262250658f, 0.266355605f, 0.270497791f, 0.274677312f, 0.278894263f, 0.28314874f, 0.287440838f,
    0.29177065f, 0.296138271f, 0.300543794f, 0.304987314f, 0.309468923f, 0.313988713f, 0.318546778f, 0.323143209f,
    0.327778098f, 0.332451536f, 0.337163615f, 0.341914425f, 0.346704056f, 0.3515326f, 0.356400144f, 0.36130678f,
    0.366252596f, 0.37123768f, 0.376262123f, 0.381326011f, 0.386429434f, 0.391572478f, 0.396755231f, 0.40197778f,
    0.407240212f, 0.412542613f, 0.417885071f, 0.42326767f, 0.428690497f, 0.434153636f, 0.439657174f, 0.445201195f,
    0.450785783f, 0.456411023f, 0.462077f, 0.467783796f, 0.473531496f, 0.479320183f, 0.48514994f, 0.49102085f,
    0.496932995f, 0.502886458f, 0.508881321f, 0.514917665f, 0.520995573f, 0.527115126f, 0.533276404f, 0.539479489f,
    0.545724461f, 0.552011402f, 0.55834039f, 0.564711506f, 0.571124829f, 0.57758044f, 0.584078418f, 0.590618841f,
    0.597201788f, 0.603827339f, 0.610495571f, 0.617206562f, 0.623960392f, 0.630757136f, 0.637596874f, 0.644479682f,
    0.651405637f, 0.658374817f, 0.665387298f, 0.672443157f, 0.67954247f, 0.686685312f, 0.693871761f, 0.701101892f,
    0.70837578f, 0.715693501f, 0.723055129f, 0.73046074f, 0.737910409f, 0.74540421f, 0.752942217f, 0.760524505f,
    0.768151147f, 0.775822218f, 0.783537792f, 0.79129794f, 0.799102738f, 0.806952258f, 0.814846572f, 0.822785754f,
    0.830769877f, 0.838799012f, 0.846873232f, 0.854992608f, 0.863157213f, 0.871367119f, 0.879622397f, 0.887923118f,
    0.896269353f, 0.904661174f, 0.913098652f, 0.921581856f, 0.930110858f, 0.938685728f, 0.947306537f, 0.955973353f,
    0.964686248f, 0.97344529f, 0.98225055f, 0.991102097f, 1.0f};

inline uint mat_length(ImageInfo im) { return im.length & 0x1fffffffu; }

// Pixel i of a picture, whose smaller copies count on from it. gpu.rs says how it lies there.
inline float3 mat_at(ImageInfo im, const device float4 *pixels, uint i) {
    if (im.length >> 31 == 0u) return pixels[im.offset + i].xyz;
    const device uint *words = (const device uint *)pixels + im.offset;
    bool grey = (im.length >> 30 & 1u) != 0u, srgb = (im.length >> 29 & 1u) != 0u;
    uint n = im.width * im.height;
    if (i < n) {
        uint c = grey ? words[i / 4u] >> (i % 4u * 8u) : words[i];
        uint3 b = grey ? uint3(c & 255u) : uint3(c & 255u, c >> 8 & 255u, c >> 16 & 255u);
        return srgb ? float3(mat_srgb[b.x], mat_srgb[b.y], mat_srgb[b.z]) : float3(b) / 255.0f;
    }
    i -= n;
    if (grey) {
        float x = float(words[(n + 3u) / 4u + i / 2u] >> (i % 2u * 16u) & 65535u) / 65535.0f;
        return float3(x * x);
    }
    uint c = words[n + i];
    float3 x = float3(float(c & 1023u), float(c >> 10 & 1023u), float(c >> 20 & 1023u)) / 1023.0f;
    return x * x;
}

// Bob repeats each photo tile but clamps bilinear taps at that tile's border.
// ImageInfo.offset is a pixel offset, so a photo and the HDRI can share a buffer.
inline float3 mat_texel(ImageInfo im, float2 uv, const device float4 *pixels) {
    if (im.width == 1 && im.height == 1) return mat_at(im, pixels, 0u);
    uint2 size(im.width, im.height);
    float2 xy = float2(fract(uv.x), 1.0f - fract(uv.y)) * float2(size);
    float2 pos = clamp(xy - 0.5f, 0.0f, max(float2(size) - 1.001f, 0.0f));
    uint2 a = min(uint2(pos), size - 1u), b = min(a + 1u, size - 1u);
    float2 t = fract(pos);
    uint row0 = a.y * im.width, row1 = b.y * im.width;
    return mix(mix(mat_at(im, pixels, row0 + a.x), mat_at(im, pixels, row0 + b.x), t.x),
               mix(mat_at(im, pixels, row1 + a.x), mat_at(im, pixels, row1 + b.x), t.x), t.y);
}

inline float3 mat_photo(ImageInfo im, const device float4 *pixels, float3 p, float3 weight) {
    if (!im.width || !im.height) return float3(0.0f);
    float4 uv = float4(p.xy, p.yz * (float(im.width) / float(im.height))) + im.phase;
    float3 c = 0.0f;
    if (weight.x > 1e-3f) c += weight.x * mat_texel(im, uv.yw, pixels);
    if (weight.y > 1e-3f) c += weight.y * mat_texel(im, uv.xw, pixels);
    if (weight.z > 1e-3f) c += weight.z * mat_texel(im, uv.xz, pixels);
    return c / max(weight.x + weight.y + weight.z, 1e-12f);
}

// Where a picture lies on a surface by its UVs, as Ctx::uv in render.rt: at.xy the place, at.z 1 where
// the surface has UVs, duv the normalized pixel footprint along u and v, and the ways u and v run.
struct Sheet { float3 at, u, v; float2 duv; };

inline float3 mat_pixel(ImageInfo im, const device float4 *pixels, uint3 copy, float x, float y) {
    uint i = copy.x + (uint(y) % copy.z) * copy.y + uint(x) % copy.y;
    // Past the smallest copy is the smallest.
    return mat_at(im, pixels, min(i, max(mat_length(im), 1u) - 1u));
}

// Bilinear lookup of a repeating picture. A copy is where it starts, its width and height.
inline float3 mat_around(ImageInfo im, const device float4 *pixels, uint3 copy, float2 uv) {
    float x = fract(uv.x) * float(copy.y) + float(copy.y) - 0.5f;
    float y = (1.0f - fract(uv.y)) * float(copy.z) + float(copy.z) - 0.5f;
    return mix(mix(mat_pixel(im, pixels, copy, x, y), mat_pixel(im, pixels, copy, x + 1.0f, y), fract(x)),
               mix(mat_pixel(im, pixels, copy, x, y + 1.0f), mat_pixel(im, pixels, copy, x + 1.0f, y + 1.0f), fract(x)), fract(y));
}

inline uint3 mat_smaller(uint3 copy) { return max(copy.y, copy.z) == 1u ? copy : uint3(copy.x + copy.y*copy.z, max(copy.y/2u, 1u), max(copy.z/2u, 1u)); }

// sheet() in uv.rt: between the two copies whose texels are about as big as what the ray covers.
inline float3 mat_sheet(ImageInfo im, const device float4 *pixels, thread const Sheet &sheet, float3 offset) {
    if (!im.width || !im.height || !mat_length(im)) return float3(0.0f);
    float2 uv = sheet.at.xy + float2(dot(offset, sheet.u) / float(im.width), dot(offset, sheet.v) / float(im.height));
    if (!isfinite(uv.x) || !isfinite(uv.y)) return float3(0.0f);
    float n = max(sheet.duv.x * float(im.width), sheet.duv.y * float(im.height));
    uint3 copy = uint3(0u, im.width, im.height);
    for (; n >= 2.0f && max(copy.y, copy.z) > 1u; n *= 0.5f) copy = mat_smaller(copy);
    float3 c = mat_around(im, pixels, copy, uv);
    return n > 1.0f ? mix(c, mat_around(im, pixels, mat_smaller(copy), uv), saturate(n - 1.0f)) : c;
}

// Match turn() in render.rt. The transpose maps noise gradients back to the part.
constant float3x3 mat_turn = float3x3(float3(0.0f, -0.8f, -0.6f),
                                     float3(0.8f, 0.36f, -0.48f),
                                     float3(0.6f, -0.48f, 0.64f));

// What keeps a real surface from looking computed: finish() in render.rt.
inline void mat_finish(const device RawMat &m, float3 p, float fp, thread Mat &out, thread float3 &n) {
    float3 q = (mat_turn * p) * m.thin.w;
    float4 noise = mat_fbm(q, 3);
    float v = noise.w - 0.5f;
    float3 g = noise.xyz;
    if (m.grain.w == 2.0f) {
        out.base *= 1.0f + 0.4f*v;
        out.rough += (0.2f + out.rough) * max(v, -0.1f);
        n = unit(n - (transpose(mat_turn) * g)*0.02f);
        return;
    }
    float tone = 1.0f + 0.5f*v;
    float k = m.thin.w * 40.0f;
    float near = saturate(1.5f - fp*k*6.0f);
    // Threads along the piece and across it, over and under, on the side the surface faces most.
    float3 s = m.grain.xyz, t = cross(m.thin.xyz, s), up = cross(s, t);
    if (abs(dot(n, s)) > 0.7f) s = up;
    else if (abs(dot(n, t)) > 0.7f) t = up;
    float2 xy = float2(dot(p, s), dot(p, t)) * k, cell = floor(xy);
    float2 c = xy - cell - 0.5f;
    float id = cell.x;
    if (fract((cell.x + cell.y)*0.5f) != 0.0f) {
        c = c.yx;
        id = cell.y + 0.5f;
        float3 swap = s; s = t; t = swap;
    }
    float cc = 1.0f - 4.0f*c.x*c.x, dd = 1.0f - 1.6f*c.y*c.y;
    g = (transpose(mat_turn) * g)*0.02f - (s*(4.0f*c.x*dd) + t*(1.6f*c.y*cc))*near;
    tone += near*(0.5f*cc*dd - 0.3f + 0.3f*(mat_hash(long(id*2.0f), 1, 23) - 0.5f));
    out.base *= tone;
    n = unit(n - (g - n*dot(g, n)));
}

// Rotate the nearest lens axis by at most pi/16. Keep the radius error
// and the small angular displacement separate from the leading product.
inline float4 ripple_lens(constant Ground &ground, uint2 disk, float tilt) {
    uint sector = (disk.y + 0x08000000u) >> 28;
    constant Lattice &axes = ground.pattern[4 + (sector & 3u)];
    float4 a = (sector & 4u) ? axes.offset : axes.cell;
    float4 b = (sector & 4u) ? -axes.cell : axes.offset;
    int angle = as_type<int>(disk.y << 4);
    // Split the signed turn into exact floats. The low term also corrects float pi.
    float turns = float(angle >> 8) * 0x1p-27f;
    float x = turns * M_PI_F;
    float dx = fma(turns, M_PI_F, -x) - turns * 8.742278e-8f
             + float(disk.y & 15u) * (M_PI_F * 0x1p-31f);
    float t = x*x;
    // Rotate by the quadratic cosine term separately so its rounding error
    // does not move the ripple pattern when multiplied by a distant anchor.
    float halfT = -0.5f*t;
    float sinMinusX = dx*(1.0f+halfT) + x*t*(-1.0f/6 + t*(1.0f/120 - t*(1.0f/5040)));
    float cosTail = -0.5f*fma(x,x,-t) - x*dx + t*t*(1.0f/24 - t*(1.0f/720 - t*(1.0f/40320)));
    float area = uniform01(disk.x);
    float tail = float(as_type<int>(disk.x - uint(area * 0x1p32f))) * 0x1p-32f;
    float r = sqrt(area);
    if (sector & 8u) r = -r;
    float dr = area > 0 ? 0.5f * (fma(-r, r, area) + tail) / r : 0;
    float2 linear = fma(b.xy, float2(x), a.xy);
    float2 diff = linear - a.xy;
    float2 correction = (a.xy - (linear - diff)) + fma(b.xy, float2(x), -diff);
    float2 dir = fma(a.xy, float2(halfT), linear);
    correction += fma(a.xy, float2(halfT), linear - dir);
    correction += a.zw*(1.0f+halfT) + b.zw*x + a.xy*cosTail + b.xy*sinMinusX;
    float2 hi = dir * r;
    float2 lo = fma(dir, float2(r), -hi) + dir*dr + (correction + dir*tilt)*r;
    return float4(hi, lo);
}

// Keep subpixel jitter separate until the horizontal viewing direction is known.
inline float4 ripple_view(constant Config &cfg, uint4 screen, uint2 disk, float3 d) {
    float4 v = cfg.ground.ripple[2];
    if (cfg.forward.w == 0.0f) {
        float4 scales = cfg.ground.phase;
        uint bits = uint(scales.w);
        float2 pixel = (float2(screen.xy) - float2(cfg.frame.xy) * 0.5f) * scales.x
                     + float2(screen.zw >> (32u-bits)) + 0.5f;
        float2 jitter = float2(as_type<int2>((screen.zw << bits) ^ 0x80000000u)) * scales.y;
        v += cfg.ground.ripple[0] * pixel.x - cfg.ground.ripple[1] * pixel.y;
        v.zw += (cfg.right.xy * jitter.x - cfg.up.xy * jitter.y) * cfg.params.z;
        if (cfg.right.w > 0.0f) {
            float4 lens = ripple_lens(cfg.ground, disk, (pixel.x + jitter.x*scales.x) * scales.z);
            float2 dir = v.xy - lens.xy;
            float2 diff = v.xy - dir;
            v.zw += (v.xy - (dir + diff)) + (diff - lens.xy) - lens.zw;
            v.xy = dir;
        }
    }
    v.w += 1e-9f / max(abs(dot(d, cfg.forward.xyz)), 1e-9f);
    return v;
}

// Patterns use the part centre or ground anchor. Photos retain their world-space phase.
inline Mat eval_material(const device RawMat &m, float3 pw, float3 local, float3 p, thread float3 &n,
                         float3 d, float4 view, float fp, float footprint, const device ImageInfo *info,
                         const device float4 *pixels, thread const Sheet &sheet, float3 origin,
                         constant Ground *ground = nullptr, bool split = false) {
    Mat out;
    out.base = m.color.xyz;
    out.emit = m.emission.xyz;
    out.metallic = m.pbr.x;
    out.rough = m.pbr.y;
    uint kind = uint(m.pattern.x);
    float bump = m.pattern.y, gloss = 0.0f;
    float3 detail = p;
    if (kind) {
        constant Lattice *base = ground ? ground->pattern : nullptr;
        float scale = m.secondary.w;
        float4 board = float4(1, 0, 0, 0);
        // Wood and marble run along the piece, however it lies.
        bool along = kind == SH_WOOD || kind == SH_MARBLE;
        float3 ax = m.grain.xyz, ay = unit(cross(m.thin.xyz, ax)), az = cross(ax, ay);
        if (along) p = float3(dot(p, ax), dot(p, ay), dot(p, az));
        if (kind == SH_WOOD && m.pattern.z != 0.0f) {
            board = mat_planks(p, m.pattern.z, fp, ground, split, view);
        }
        // Keep faces on a cell boundary (e.g. the ground plane) in one cell.
        float3 q = p*scale + 1.234e-4f;
        if (split && kind != SH_WOOD) q.xy = view.zw + 1.234e-4f;
        if (ground && (kind == SH_CHECKER || kind == SH_STRIPES)) q += ground->phase.xyz;
        float safeScale = max(scale, 1e-3f);
        float e = 0.025f / safeScale;
        float s, stone = 0.0f, far = 0.0f;
        float3 grad = 0.0f, lean = 0.0f;
        long3 cells = 0;
        if (kind == SH_VORONOI) {
            if (ground) {
                cells = long3(base->cell.xyz);
                if (split) cells += long3(long2(clamp(view.xy, -4.6e18f, 4.6e18f)), 0);
                q += base->offset.xyz;
            } else if (bump > 0.0f || any(view.xyz != 0.0f)) {
                // Add the bias and bump step after removing whole cells so neither rounds away.
                float3 whole = clamp(floor(p*scale), -4.6e18f, 4.6e18f);
                cells = long3(whole);
                q = fma(p, float3(scale), -whole) + view.xyz*scale + 1.234e-4f;
            }
            float4 samples = bump > 0.0f ? mat_voronoi<true>(q, cells, e*scale) : mat_voronoi<false>(q, cells);
            s = samples.w;
            grad = samples.xyz;
        } else if (kind == SH_GRADIENT) {
            s = saturate(0.5f + 0.5f*local.z / max(m.tex.w, 1e-9f));
        } else if (kind == SH_NOISE || kind == SH_ALPINE) {
            float4 noise = mat_fbm(q, 5, base, bump > 0.0f ? 0.0f : fp*scale);
            grad = noise.xyz;
            s = noise.w;
        } else if (kind == SH_RIPPLE) {
            s = 0.0f;
            if (bump > 0.0f && n.z != 0.0f) {
                float2 v = base ? view.xy + view.zw : d.xy + float2(0, 1e-9f);
                float inv = rsqrt(max(dot(v,v), 1e-30f));
                float3 f = float3(v * inv, 0);
                float3 side = float3(-f.y, f.x, 0.0f);
                float3 uv = float3(dot(q, f), dot(q, side)*0.25f, q.z);
                float2 anchor = 0;
                if (base) {
                    // Correct both the angle and length before rotating the distant anchor.
                    float a = max(abs(f.x), abs(f.y)), b = min(abs(f.x), abs(f.y));
                    float aa = a*a;
                    float adjust = 0.5f * (fma(-b, b, 1.0f-aa) + fma(-a, a, aa));
                    float2 err = fma(v, float2(inv), -f.xy) + ((view.xy - v) + view.zw) * inv;
                    err += f.xy * (adjust - dot(f.xy, err));
                    float2 hi = base->cell.xy, lo = base->offset.xy;
                    float2 x(f.x, -0.25f*f.y), y(f.y, 0.25f*f.x);
                    float2 u = rint(hi.x*x), w = rint(hi.y*y);
                    anchor = u + w;
                    uv.xy += select((w-anchor)+u, (u-anchor)+w, abs(u) >= abs(w));
                    uv.xy += fma(float2(hi.x), x, -u) + fma(float2(hi.y), y, -w) + lo.x*x + lo.y*y;
                    uv.xy += float2(dot(hi,err), 0.25f * dot(hi,float2(-err.y,err.x)));
                }
                float3 g = mat_fbm<true>(uv, 4, base, 0.0f, anchor).xyz;
                grad = (f*g.x + side*(g.y*0.25f)) * abs(n.z);
            }
        } else if (kind == SH_WOOD && split) {
            float2 factors = ground->boards.cell.zw;
            float2 shift = rint(board.zw*factors + view.zw);
            // Five pattern units span an integer number of cells in every fibre layer.
            shift.x = 5.0f*floor((view.x + shift.x)*0.2f + 0.5f) - view.x;
            float2 tail = board.zw * ground->boards.offset.zw;
            q.xy = fma(board.zw, factors, -shift) + tail + view.zw + 1.234e-4f;
            view.xy += shift;
            s = mat_wood<true>(q, ground, fp*scale, view.xy);
        } else if (kind == SH_BRICK) {
            // A flat face on a joint takes the pattern from half a brick further in (pattern_at).
            q.z = (p.z*scale + 1.234e-4f)*1.6f;
            float3 phase = ground ? ground->phase.xyz : float3(0);
            q += 0.5f * float3(abs(n) > 0.99999f && fract(q + phase) < 2.5e-4f);
            float4 noise = mat_fbm(q*3.0f, 3, base, fp*scale*3.0f);
            q += phase;
            grad = noise.xyz * 0.45f;
            stone = 0.15f * noise.w;
            s = mat_mortar(q) ? 1.0f : stone;
        } else {
            s = mat_pattern(kind, q, ground, fp*scale);
        }
        out.base = mix(m.color.xyz, m.secondary.xyz, s) * (board.x * (1.0f - 0.8f*board.y));
        out.rough = mix(out.rough, 0.9f, board.y);
        if (kind == SH_ALPINE) {
            float height = local.z - m.pattern.z;
            float rock = 1.0f - smoothstep(0.62f, 0.8f, n.z + (s - 0.5f)*0.3f);
            float snow = smoothstep(-0.03f, 0.03f,
                height / max(m.tex.w, 1e-9f) + (s - 0.5f)*0.2f)
                * smoothstep(0.45f, 0.65f, n.z + (s - 0.5f)*0.2f);
            float grain = mat_fbm(q*5.0f, 3, base ? base+5 : nullptr).w;
            out.base = mix(mix(m.color.xyz * (0.7f + 0.6f*s),
                               m.secondary.xyz * (0.6f + 0.8f*grain), rock),
                           float3(0.9f, 0.92f, 0.96f), snow);
            out.rough = 0.9f - 0.45f*snow;
        }
        if (m.emission.w > 0.0f) out.emit *= s;
        // Lengths go by the pattern of the preset.
        float sm = scale / (kind == SH_BRICK ? 9.0f : kind == SH_WINDOWS ? 0.3f : 4.0f);
        if (kind == SH_BRICK) {
            far = smoothstep(0.3f, 1.5f, fp*scale);
            long3 origin = base ? long3(base[3].cell.xyz) + long3(base[3].offset.xyz) : long3(0);
            mat_brick(m, q, origin, s, stone*3.0f, far, out.base, lean);
        }
        if (m.pattern.z > 0.0f && (kind == SH_BRICK || kind == SH_WINDOWS || kind == SH_NOISE)) {
            out.base *= mat_grime((pw + origin)*sm, (p.z + m.tex.w)*sm, (m.tex.w - p.z)*sm, n, m.pattern.z);
        }
        if (kind == SH_WINDOWS && abs(n.z) < 0.5f) {
            gloss = mat_windows(m, p, n, d, fp*scale, out, lean);
            out.metallic *= 1.0f - gloss;
            out.rough = mix(out.rough, 0.03f, gloss);
        }
        // Bob projects the bump onto the surface before the brick tilt.
        float3 surface = n;
        if (any(lean != 0.0f)) n = unit(n + lean);
        if (kind == SH_MARBLE || kind == SH_WOOD) {
            out.rough = clamp(out.rough + (s - 0.5f)*0.1f, 0.02f, 1.0f);
        }
        // The grain of wood is too fine to be felt from afar, or in light scattered from it.
        if (bump > 0.0f && kind != SH_WINDOWS && (kind != SH_WOOD || fp*scale < 0.2f)) {
            float3 g;
            if (kind == SH_NOISE || kind == SH_ALPINE || kind == SH_RIPPLE) {
                g = grad*scale;
            } else if (kind == SH_STRIPES) {
                float next = mat_pattern(SH_STRIPES, q + e*scale);
                g = float3(0, 0, (next - s) / e);
            } else {
                // Mortar edges use finite differences over the analytic stone gradient.
                for (uint axis = 0; axis < 3; ++axis) {
                    float3 sampleP = q;
                    sampleP[axis] += e*scale;
                    float value;
                    if (kind == SH_BRICK)
                        value = mat_mortar(sampleP) ? 1.0f : stone + grad[axis]*e*scale;
                    else if (kind == SH_VORONOI)
                        // The next layer of sites starts two cells from the original cell origin.
                        value = grad[axis] <= 2.0f - (sampleP[axis] - floor(q[axis]))
                            ? grad[axis] : mat_voronoi<false>(sampleP, cells).w;
                    else if (kind == SH_WOOD && split)
                        value = mat_wood<true>(sampleP, ground, fp*scale, view.xy);
                    else
                        value = mat_pattern(kind, sampleP, ground, fp*scale);
                    g[axis] = (value - s) / e;
                }
            }
            if (along) g = ax*g.x + ay*g.y + az*g.z;
            n = unit(n - (g - surface*dot(g, surface))*((1.0f - far)*bump*0.02f / safeScale * scale));
        }
    }

    if (m.grain.w > 1.0f && fp*m.thin.w < 0.3f) mat_finish(m, local, fp, out, n);
    if (m.fx.y > 0.0f) {
        float wear = m.fx.y;
        float sm = fp > 0.1f ? 0.534f : mat_fbm(detail*25.0f + float3(3.1f, 7.7f, 1.3f), 4,
                                               ground ? ground->wear : nullptr, fp*25.0f).w;
        out.base *= 1.0f - 0.12f*wear*sm;
        out.rough += wear*0.25f*smoothstep(0.4f, 0.8f, sm);
        float fade = saturate(1.0f - fp*500.0f);
        if (fade > 0.0f) {
            float3 g = transpose(mat_turn) * mat_fbm(mat_turn * detail * 250.0f, 3, ground ? ground->wear+4 : nullptr).xyz;
            n = unit(n - (g - n*dot(g, n)) * (wear*0.02f*fade));
        }
    }

    if (m.edge.w > 0.0f) {
        float variation = fp > 0.1f ? 0.515f : mat_fbm(mat_turn * detail * 30.0f, 5, ground ? ground->rough : nullptr).w;
        out.rough += m.edge.w * 0.3f * smoothstep(0.3f, 0.85f, variation);
    }
    // Pictures: by the UVs of the surface if it has them, else boxed.
    float tile = m.pattern.w < 0.0f ? 1.0f : max(m.pattern.w, 1e-3f);
    bool laid = sheet.at.z > 0.0f;
    float3 weight = n*n;
    weight *= weight;
    bool3 centred = (as_type<uint>(m.texLow.w) & uint3(1,2,4)) != 0u;
    float3 uv = (ground ? detail : select(pw, local, centred)) / tile;
#define LOOK(i, offset) (laid ? mat_sheet(info[(i)-1u], pixels, sheet, offset) : mat_photo(info[(i)-1u], pixels, uv + offset / float(info[(i)-1u].width), weight))
    uint coat = m.maps.x, tilt = m.maps.y;
    if (m.images.x > 0) {
        float3 c = LOOK(m.images.x, float3(0.0f));
        out.base = c * m.color.xyz;
        out.emit *= c;
    }
    if (m.images.y > 0) {
        out.rough = lum(LOOK(m.images.y, float3(0.0f)));
    }
    out.clearcoat = saturate(coat > 0u ? lum(LOOK(coat, float3(0.0f))) : m.finish.x);
    if (tilt > 0u || (m.images.z > 0 && bump != 0.0f)) {
        float3 t = sheet.u, b = sheet.v;
        // Slopes along the tangents: of a normal map (OpenGL style, v up), or of the heights.
        if (tilt > 0u) {
            if (!laid) onb(n, t, b);
            float3 c = LOOK(tilt, float3(0.0f));
            n = unit(n - (t*(0.5f - c.x) + b*(0.5f - c.y)) * ((bump > 0.0f ? bump : 1.0f) / max(c.z - 0.5f, 1e-3f)));
        } else if (laid) {
            float h = lum(LOOK(m.images.z, float3(0.0f))), dx = lum(LOOK(m.images.z, t)) - h, dy = lum(LOOK(m.images.z, b)) - h;
            n = unit(n - (t*dx + b*dy)*bump);
        } else {
            ImageInfo im = info[m.images.z-1];
            float stepSize = m.maps.z != 0u ? max(1.0f, footprint * float(im.width) / tile) : 1.0f;
            if (stepSize >= 2.0f && ((im.width | im.height) & 1u) == 0) {
                // Sum the preceding level sizes without a divergent loop.
                uint level = min(ctz(im.width | im.height), (as_type<uint>(stepSize) >> 23) - 127u);
                uint area = im.width * im.height;
                im.width >>= level;
                im.height >>= level;
                im.offset += area + (area - 4u * im.width * im.height) / 3u;
                float4 q = float4(uv.xy, uv.yz * (float(im.width) / float(im.height))) + im.phase;
                float3 g = 0.0f;
                float e = 0.0f;
                if (weight.x > 1e-3f) {
                    float3 a = mat_texel(im, q.yw, pixels) * weight.x;
                    g.yz += a.xy;
                    e += a.z;
                }
                if (weight.y > 1e-3f) {
                    float3 a = mat_texel(im, q.xw, pixels) * weight.y;
                    g.xz += a.xy;
                    e += a.z;
                }
                if (weight.z > 1e-3f) {
                    float3 a = mat_texel(im, q.xz, pixels) * weight.z;
                    g.xy += a.xy;
                    e += a.z;
                }
                float inv = 1.0f / (weight.x + weight.y + weight.z);
                g *= inv;
                g -= n * dot(n, g);
                float variance = max(0.0f, e * inv - dot(g, g)) * bump * bump;
                float alpha = out.rough * out.rough;
                out.rough = sqrt(sqrt(alpha * alpha + variance));
                n = unit(n - g * bump);
            } else {
                onb(n, t, b);
                float stepUV = stepSize / float(im.width);
                float h = lum(mat_photo(im, pixels, uv, weight));
                float dx = lum(mat_photo(im, pixels, uv + t*stepUV, weight)) - h;
                float dy = lum(mat_photo(im, pixels, uv + b*stepUV, weight)) - h;
                n = unit(n - (t*dx + b*dy)*(bump / stepSize));
            }
        }
    }
#undef LOOK
    out.metallic = saturate(out.metallic);
    out.rough = clamp(out.rough, 0.02f, 1.0f);
    out.transmission = m.pbr.z;
    out.ior = m.pbr.w;
    out.sheen = m.finish.y;
    out.cc_a = 0.0025f;
    out.edge = m.edge.xyz;
    out.f0 = m.detail.z + gloss*0.6f*lum(m.secondary.xyz);
    out.bt = float3(m.images.w == 1u ? local.xy : m.images.w == 2u ? float2(-local.y, local.x) : float2(0), 0);
    out.asp = m.finish.z;
    out.lam = false;
    return out;
}
