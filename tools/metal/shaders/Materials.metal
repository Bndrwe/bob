// Port of Bob's material evaluator (src/render.rt). Pattern numbers match src/mesh.rt.
enum PatternKind : uint {
    SH_CHECKER = 1, SH_NOISE, SH_MARBLE, SH_WOOD, SH_GRADIENT, SH_BRICK,
    SH_VORONOI, SH_WAVE, SH_STRIPES, SH_ALPINE, SH_WINDOWS, SH_RIPPLE
};

// Bob hashes signed lattice coordinates with wrapping 64-bit arithmetic.
// Keep all 64 bits until the final step so that CPU and GPU agree on each cell.
inline float mat_hash(long x, long y, long z) {
    ulong h = (ulong(x) * 73856093ul) ^ (ulong(y) * 19349663ul) ^ (ulong(z) * 83492791ul);
    h = (h ^ (h >> 33)) * 0xff51afd7ed558ccdul;
    h = (h ^ (h >> 33)) * 0xc4ceb9fe1a85ec53ul;
    return float((h ^ (h >> 33)) & 0xFFFFFFul) * (1.0f / 16777216.0f);
}

// Cubically interpolated value noise. xyz are the gradient and w is the value.
inline float4 mat_noise(float3 p) {
    float3 cell = floor(p);
    long3 c = long3(clamp(cell, -4.6e18f, 4.6e18f));
    float3 t = p - cell;
    float3 f = t*t*(3.0f - 2.0f*t);
    float v000 = mat_hash(c.x,   c.y,   c.z);
    float v100 = mat_hash(c.x+1, c.y,   c.z);
    float v010 = mat_hash(c.x,   c.y+1, c.z);
    float v110 = mat_hash(c.x+1, c.y+1, c.z);
    float v001 = mat_hash(c.x,   c.y,   c.z+1);
    float v101 = mat_hash(c.x+1, c.y,   c.z+1);
    float v011 = mat_hash(c.x,   c.y+1, c.z+1);
    float v111 = mat_hash(c.x+1, c.y+1, c.z+1);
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

inline float4 mat_fbm(float3 q, uint octaves) {
    float4 result = 0.0f;
    float amplitude = 0.5f, frequency = 1.0f;
    for (uint i = 0; i < octaves; ++i) {
        float4 noise = mat_noise(q);
        result.xyz += noise.xyz * (frequency * amplitude);
        result.w += noise.w * amplitude;
        q = q * 2.03f + float3(1.7f, 9.2f, 3.1f);
        amplitude *= 0.5f;
        frequency *= 2.03f;
    }
    return result / (1.0f - 2.0f * amplitude);
}

inline float mat_voronoi(float3 p) {
    long3 cell = long3(clamp(floor(p), -4.6e18f, 4.6e18f));
    float best2 = 1.0f;
    for (int x = -1; x <= 1; ++x) {
        for (int y = -1; y <= 1; ++y) {
            for (int z = -1; z <= 1; ++z) {
                long3 c = cell + long3(x, y, z);
                float3 d = (float3(c) - p) + float3(mat_hash(c.x, c.y, c.z),
                    mat_hash(c.y, c.z, c.x + 7), mat_hash(c.z, c.x, c.y + 13));
                best2 = min(best2, dot(d, d));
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

inline float mat_pattern(uint kind, float3 q, bool far = false) {
    switch (kind) {
        case SH_CHECKER: {
            float3 cell = floor(q);
            return 2.0f * fract(0.5f * (cell.x + cell.y + cell.z));
        }
        case SH_MARBLE: {
            float phase = q.x*0.6f + q.z*0.4f + 6.0f*mat_fbm(q*0.8f, 6).w;
            float v = 1.0f - abs(sin(phase));
            float v2 = v*v;
            return 0.85f*v2*v2*v2 + 0.15f*mat_fbm(q*3.0f, 3).w;
        }
        case SH_WOOD: {
            // Rings that darken toward their end, no two the same, with fibres and short dark pores.
            float f = 8.0f*(length(float2(q.y + 3.7f, q.z*1.6f + 2.3f))
                + 0.8f*mat_fbm(q*float3(0.35f, 0.7f, 0.7f), 3).w);
            float ring = fract(f);
            float late = ring*ring*ring * (1.0f - smoothstep(0.9f, 1.0f, ring))
                * (0.4f + 0.6f*mat_hash(long(floor(f)), 5, 9));
            if (far) return 0.75f*late + 0.16f;  // the mean of the fibres
            float fibre = 0.6f*mat_noise(q*float3(0.8f, 24.0f, 24.0f)).w
                + 0.4f*mat_noise(q*float3(2.0f, 80.0f, 80.0f)).w;
            float pore = smoothstep(0.7f, 0.85f, mat_noise(q*float3(7.0f, 130.0f, 130.0f)).w);
            return saturate(0.75f*late + 0.55f*(fibre - 0.25f) + 0.3f*pore);
        }
        case SH_VORONOI: return mat_voronoi(q);
        case SH_WAVE: return 0.5f + 0.5f*sin(2.0f*(q.x + mat_fbm(q*0.5f, 3).w));
        case SH_STRIPES: return 2.0f * fract(floor(q.z) * 0.5f);
        default: return 0.0f;
    }
}

// Staggered floorboards, or for a negative width long boards glued side by side. Return per-board tone
// and the fraction covered by a joint.
inline float2 mat_planks(thread float3 &p, float width, float fp) {
    bool glued = width < 0.0f;
    float w = abs(width), len = w * (glued ? 1e4f : 7.0f);
    float row = floor(p.y / w);
    float u = p.x / len + mat_hash(long(row), 3, 11);
    float h = mat_hash(long(floor(u)), long(row), 5);
    float fy = (p.y/w - row)*w, fx = fract(u)*len;
    float edge = min(min(fy, w - fy), min(fx, len - fx));
    p += float3(h*40.0f, fract(h*7.0f)*4.0f, h);
    float gap = 1.0f - smoothstep(0.0008f, 0.0009f + fp, edge);
    return glued ? float2(0.88f + 0.24f*h, 0.25f*gap) : float2(0.8f + 0.35f*h, gap);
}

// Another number from 0 to 1 out of the one that mat_hash gave: again() in render.rt.
inline float mat_again(float x) { return fract(x * 61.0f); }

// Bricks at q in pattern space, each with its own tone and a little askew: brick() in render.rt.
inline void mat_brick(const device RawMat &m, float3 q, float s, float v, float far,
                      thread float3 &base, thread float3 &lean) {
    float row = floor(q.z);
    float a = mat_hash(long(floor((q.x + row)*0.5f)), long(floor((q.y + row)*0.5f)), long(row));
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
inline float2 mat_inside(float2 o, float2 e, float wide, float bay, float r) {
    bool up = e.y > 0.0f;
    float tu = ((e.x > 0.0f ? wide : 0.0f) - o.x) / e.x, tv = ((up ? 0.96f : 0.1f) - o.y) / e.y;
    float t = min(min(tu, tv), 1.0f + 1.5f*r), shade = 0.45f + 0.35f*r;
    if (t == tv) {
        shade = up ? 0.75f : 0.2f;
        if (up && max(abs(fract((o.x + e.x*t)*bay*2.0f) - 0.5f)*3.0f, abs(fract(t*1.6f) - 0.5f)) < 0.36f) shade = 5.0f;
    }
    float deep = 0.25f + 0.4f*mat_again(r);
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
    long f = long(m.tex.x*7.3f + m.tex.y*3.1f + copysign(5.0f, side ? n.x : n.y));
    float lit = m.emission.w > 0.0f ? m.emission.w : 0.5f;
    float all = mat_hash(long(fl), f, 7);
    float wide = floor(1.0f + 5.0f*all), g = floor(o.x/wide);
    float on = mat_hash(long(g), long(fl), f), r = mat_again(on);
    float bright = on < lit || mat_again(all) < lit*0.3f ? 0.2f + 0.8f*r*r : 0.0f;
    float h = mat_hash(long(half_), long(fl), f);
    float x = (h - 0.5f)*0.016f + (o.x*2.0f - half_ - 0.5f)*0.006f;
    o -= float2(g*wide, fl);
    float2 seen = fl > 0.0f && 1.0f - o.y < 0.68f*r + 0.45f*h - 0.54f ? float2(0.45f, 0.35f) : mat_inside(o, e, wide, bay, r);
    float a = smoothstep(0.05f, 0.7f, fp);
    gl *= 1.0f - a;
    float light = bright*(seen.y*gl + 0.37f*a), c = seen.x*gl + 0.05f*a;
    gl += 0.64f*a;
    float t = 0.4f*mat_again(float(f)*0.017f) + 0.5f*mat_again(r);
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
    uint2 size(im.width, im.height);
    uv.y *= float(im.width) / float(im.height);
    float2 xy = float2(fract(uv.x), 1.0f - fract(uv.y)) * float2(size);
    float2 pos = clamp(xy - 0.5f, 0.0f, max(float2(size) - 1.001f, 0.0f));
    uint2 a = min(uint2(pos), size - 1u), b = min(a + 1u, size - 1u);
    float2 t = fract(pos);
    uint row0 = a.y * im.width, row1 = b.y * im.width;
    return mix(mix(mat_at(im, pixels, row0 + a.x), mat_at(im, pixels, row0 + b.x), t.x),
               mix(mat_at(im, pixels, row1 + a.x), mat_at(im, pixels, row1 + b.x), t.x), t.y);
}

inline float3 mat_photo(ImageInfo im, const device float4 *pixels, float3 p,
                        float3 offset, float3 n, float scale) {
    if (!im.width || !im.height) return float3(0.0f);
    p = p / scale + offset / float(im.width);
    float3 weight = n*n;
    weight *= weight;
    float3 c = 0.0f;
    if (weight.x > 1e-3f) c += weight.x * mat_texel(im, p.yz, pixels);
    if (weight.y > 1e-3f) c += weight.y * mat_texel(im, p.xz, pixels);
    if (weight.z > 1e-3f) c += weight.z * mat_texel(im, p.xy, pixels);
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

inline uint3 mat_smaller(uint3 copy) { return uint3(copy.x + copy.y*copy.z, max(copy.y/2u, 1u), max(copy.z/2u, 1u)); }

// sheet() in uv.rt: between the two copies whose texels are about as big as what the ray covers.
inline float3 mat_sheet(ImageInfo im, const device float4 *pixels, thread const Sheet &sheet, float3 offset) {
    if (!im.width || !im.height || !mat_length(im)) return float3(0.0f);
    float2 uv = sheet.at.xy + float2(dot(offset, sheet.u) / float(im.width), dot(offset, sheet.v) / float(im.height));
    if (!isfinite(uv.x) || !isfinite(uv.y)) return float3(0.0f);
    float n = max(sheet.duv.x * float(im.width), sheet.duv.y * float(im.height));
    uint3 copy = uint3(0u, im.width, im.height);
    for (; n >= 2.0f && copy.x < mat_length(im); n *= 0.5f) copy = mat_smaller(copy);
    float3 c = mat_around(im, pixels, copy, uv);
    return n > 1.0f ? mix(c, mat_around(im, pixels, mat_smaller(copy), uv), saturate(n - 1.0f)) : c;
}

inline float4 mat_pixel4(ImageInfo im, const device float4 *pixels, uint3 copy, float x, float y) {
    uint i = copy.x + (uint(y) % copy.z) * copy.y + uint(x) % copy.y;
    return pixels[im.offset + min(i, max(im.length, 1u) - 1u)];
}

inline float4 mat_lerp4(float4 a, float4 b, float t) {
    return float4(mix(a.xyz, b.xyz, t), mix(a.w, b.w, t));
}

inline float4 mat_around4(ImageInfo im, const device float4 *pixels, uint3 copy, float2 uv) {
    float x = fract(uv.x) * float(copy.y) + float(copy.y) - 0.5f;
    float y = (1.0f - fract(uv.y)) * float(copy.z) + float(copy.z) - 0.5f;
    float4 c0 = mat_lerp4(mat_pixel4(im, pixels, copy, x, y), mat_pixel4(im, pixels, copy, x + 1.0f, y), fract(x));
    float4 c1 = mat_lerp4(mat_pixel4(im, pixels, copy, x, y + 1.0f), mat_pixel4(im, pixels, copy, x + 1.0f, y + 1.0f), fract(x));
    return mat_lerp4(c0, c1, fract(y));
}

inline float4 mat_sheet4(ImageInfo im, const device float4 *pixels, thread const Sheet &sheet, float3 offset) {
    if (!im.width || !im.height || !im.length) return float4(0.0f);
    float2 uv = sheet.at.xy + float2(dot(offset, sheet.u) / float(im.width), dot(offset, sheet.v) / float(im.height));
    if (!isfinite(uv.x) || !isfinite(uv.y)) return float4(0.0f);
    float n = max(sheet.duv.x * float(im.width), sheet.duv.y * float(im.height));
    uint3 copy = uint3(0u, im.width, im.height);
    for (; n >= 2.0f && copy.x < im.length; n *= 0.5f) copy = mat_smaller(copy);
    float4 c = mat_around4(im, pixels, copy, uv);
    return n > 1.0f ? mat_lerp4(c, mat_around4(im, pixels, mat_smaller(copy), uv), saturate(n - 1.0f)) : c;
}

inline float mat_lin_srgb(float x) {
    return x <= 0.04045f ? x / 12.92f : pow((x + 0.055f) / 1.055f, 2.4f);
}

inline float3 mat_unpack_ink_color(uint packed) {
    float r = float((packed >> 2) & 1023u) * (1.0f / 1023.0f);
    float g = float((packed >> 12) & 1023u) * (1.0f / 1023.0f);
    float b = float((packed >> 22) & 1023u) * (1.0f / 1023.0f);
    return float3(mat_lin_srgb(r), mat_lin_srgb(g), mat_lin_srgb(b));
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

// Pattern space uses the part's bounding-box centre. Texture maps use world space.
inline Mat eval_material(const device RawMat &m, float3 pw, thread float3 &n,
                         float3 d, float fp, const device ImageInfo *info,
                         const device float4 *pixels, thread const Sheet &sheet) {
    Mat out;
    out.base = m.color.xyz;
    out.emit = m.emission.xyz;
    out.metallic = m.pbr.x;
    out.rough = m.pbr.y;
    uint kind = uint(m.pattern.x);
    float bump = m.pattern.y, gloss = 0.0f;
    float3 local = pw - m.tex.xyz;
    if (kind) {
        float3 p = local;
        float scale = m.secondary.w;
        float2 board = float2(1.0f, 0.0f);
        // Wood and marble run along the piece, however it lies.
        bool along = kind == SH_WOOD || kind == SH_MARBLE;
        float3 ax = m.grain.xyz, ay = unit(cross(m.thin.xyz, ax)), az = cross(ax, ay);
        if (along) p = float3(dot(p, ax), dot(p, ay), dot(p, az));
        if (kind == SH_WOOD && m.pattern.z != 0.0f) {
            board = mat_planks(p, m.pattern.z, fp);
        }
        // Keep faces on a cell boundary (e.g. the ground plane) in one cell.
        float3 q = p*scale + 1.234e-4f;
        float s, stone = 0.0f, far = 0.0f;
        float3 grad = 0.0f, lean = 0.0f;
        if (kind == SH_GRADIENT) {
            s = saturate(0.5f + 0.5f*p.z / max(m.tex.w, 1e-9f));
        } else if (kind == SH_NOISE || kind == SH_ALPINE) {
            float4 noise = mat_fbm(q, 5);
            grad = noise.xyz;
            s = noise.w;
        } else if (kind == SH_RIPPLE) {
            s = 0.0f;
            if (bump > 0.0f) {
                float3 f = unit(float3(d.x, d.y + 1e-9f, 0.0f));
                float3 side = float3(-f.y, f.x, 0.0f);
                float3 g = mat_fbm(float3(dot(q, f), dot(q, side)*0.25f, q.z), 4).xyz;
                grad = (f*g.x + side*(g.y*0.25f)) * abs(n.z);
            }
        } else if (kind == SH_BRICK) {
            // A flat face on a joint takes the pattern from half a brick further in (pattern_at).
            // A brick is 2 units long, its height with the joint 0.31 of that.
            q.z = (p.z*scale + 1.234e-4f)*1.6f;
            q += 0.5f * float3(abs(n) > 0.99999f && fract(q) < 2.5e-4f);
            float4 noise = mat_fbm(q*3.0f, 3);
            grad = noise.xyz * 0.45f;
            stone = 0.15f * noise.w;
            s = mat_mortar(q) ? 1.0f : stone;
        } else {
            s = mat_pattern(kind, q, fp*scale > 0.08f);
        }
        out.base = mix(m.color.xyz, m.secondary.xyz, s) * (board.x * (1.0f - 0.8f*board.y));
        out.rough = mix(out.rough, 0.9f, board.y);
        if (kind == SH_ALPINE) {
            float line = m.pattern.z != 0.0f ? m.pattern.z : m.tex.z + m.tex.w*0.35f;
            float rock = 1.0f - smoothstep(0.62f, 0.8f, n.z + (s - 0.5f)*0.3f);
            float snow = smoothstep(-0.03f, 0.03f,
                (pw.z - line) / max(m.tex.w, 1e-9f) + (s - 0.5f)*0.2f)
                * smoothstep(0.45f, 0.65f, n.z + (s - 0.5f)*0.2f);
            float grain = mat_fbm(q*5.0f, 3).w;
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
            mat_brick(m, q, s, stone*3.0f, far, out.base, lean);
        }
        if (m.pattern.z > 0.0f && (kind == SH_BRICK || kind == SH_WINDOWS || kind == SH_NOISE)) {
            out.base *= mat_grime(pw*sm, (p.z + m.tex.w)*sm, (m.tex.w - p.z)*sm, n, m.pattern.z);
        }
        if (kind == SH_WINDOWS && abs(n.z) < 0.5f) {
            gloss = mat_windows(m, p, n, d, fp*scale, out, lean);
            out.metallic *= 1.0f - gloss;
            out.rough = mix(out.rough, 0.03f, gloss);
        }
        if (any(lean != 0.0f)) n = unit(n + lean);
        if (kind == SH_MARBLE || kind == SH_WOOD) {
            out.rough = clamp(out.rough + (s - 0.5f)*0.1f, 0.02f, 1.0f);
        }
        // The grain of wood is too fine to be felt from afar, or in light scattered from it.
        if (bump > 0.0f && kind != SH_WINDOWS && (kind != SH_WOOD || fp*scale < 0.2f)) {
            float safeScale = max(scale, 1e-3f);
            float e = 0.025f / safeScale;
            float3 g;
            if (kind == SH_NOISE || kind == SH_ALPINE || kind == SH_RIPPLE) {
                g = grad*scale;
            } else {
                // Mortar edges use finite differences over the analytic stone gradient.
                for (uint axis = 0; axis < 3; ++axis) {
                    float3 sampleP = q;
                    sampleP[axis] += e*scale;
                    float value = kind == SH_BRICK
                        ? (mat_mortar(sampleP) ? 1.0f : stone + grad[axis]*e*scale)
                        : mat_pattern(kind, sampleP);
                    g[axis] = (value - s) / e;
                }
            }
            if (along) g = ax*g.x + ay*g.y + az*g.z;
            n = unit(n - (g - n*dot(g, n))*((1.0f - far)*bump*0.02f / safeScale * scale));
        }
    }

    if (m.grain.w > 1.0f && fp*m.thin.w < 0.3f) mat_finish(m, local, fp, out, n);
    if (m.fx.y > 0.0f) {
        float wear = m.fx.y;
        float sm = mat_fbm(local*25.0f + float3(3.1f, 7.7f, 1.3f), 4).w;
        out.base *= 1.0f - 0.12f*wear*sm;
        out.rough += wear*0.25f*smoothstep(0.4f, 0.8f, sm);
        float3 g = transpose(mat_turn) * mat_fbm((mat_turn * local)*250.0f, 3).xyz;
        n = unit(n - (g - n*dot(g, n)) * (wear*0.02f*saturate(1.0f - fp*500.0f)));
    }
    if (m.edge.w > 0.0f) {
        float sm = mat_fbm((mat_turn * local)*30.0f, 5).w;
        out.rough += m.edge.w*0.3f*smoothstep(0.3f, 0.85f, sm);
    }

    // Pictures: by the UVs of the surface if it has them, else boxed.
    float tile = m.pattern.w < 0.0f ? 1.0f : max(m.pattern.w, 1e-3f);
    bool laid = sheet.at.z > 0.0f;
#define LOOK(i, offset) (laid ? mat_sheet(info[(i)-1u], pixels, sheet, offset) : mat_photo(info[(i)-1u], pixels, pw, offset, n, tile))
    uint more = as_type<uint>(m.sssColor.w), coat = more & 0xffu, tilt = (more >> 16) & 0xffu, ink = more >> 24;
    bool has_ink_color = (more & 0x100u) != 0u;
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
        if (!laid) onb(n, t, b);
        // Slopes along the tangents: of a normal map (OpenGL style, v up), or of the heights.
        float3 c = LOOK(tilt > 0u ? tilt : m.images.z, float3(0.0f));
        if (tilt > 0u) {
            n = unit(n - (t*(0.5f - c.x) + b*(0.5f - c.y)) * ((bump > 0.0f ? bump : 1.0f) / max(c.z - 0.5f, 1e-3f)));
        } else {
            float h = lum(c), dx = lum(LOOK(m.images.z, t)) - h, dy = lum(LOOK(m.images.z, b)) - h;
            n = unit(n - (t*dx + b*dy)*bump);
        }
    }
#undef LOOK
    out.metallic = saturate(out.metallic);
    out.rough = clamp(out.rough, 0.02f, 1.0f);
    out.transmission = saturate(m.pbr.z);
    out.ior = max(m.pbr.w, 1.0001f);
    float r = (max(m.pbr.w, 1.0f) - 1.0f) / (max(m.pbr.w, 1.0f) + 1.0f);
    out.f0 = max(min(1.186f * r * r, 0.04f), r * r) + gloss*0.6f*lum(m.secondary.xyz);
    out.sheen = saturate(m.finish.y);
    out.alpha = saturate(m.color.w);
    out.cc_a = 0.0025f;
    out.edge = m.edge.xyz;
    out.asp = sqrt(1.0f - 0.9f*saturate(m.finish.z));
    // Spun grooves are circular, sunburst grooves radial. Roughness runs across them.
    uint brush = m.images.w & 3u;
    out.bt = brush == 1u ? float3(local.x, local.y, 0.0f) :
             brush == 2u ? float3(-local.y, local.x, 0.0f) : float3(0.0f);
    out.sss_scale = 1.0f;
    out.lam = false;
    // Straight-RGBA ink overlay: alpha=0 keeps substrate, alpha=1 is opaque non-metallic satin ink
    // (roughness 0.35, f0 0.04). Clearcoat/normal stay on top so varnish and relief coexist.
    if (ink > 0u && laid) {
        float4 rgba = mat_sheet4(info[ink - 1u], pixels, sheet, float3(0.0f));
        float a = clamp(rgba.w, 0.0f, 1.0f);
        if (a > 1e-6f) {
            float keep = 1.0f - a;
            if (has_ink_color) {
                out.base = out.base * keep + mat_unpack_ink_color(m.images.w) * a;
            } else {
                float3 pm_c = clamp(rgba.xyz, float3(0.0f), float3(a));
                out.base = out.base * keep + pm_c;
            }
            out.metallic *= keep;
            out.rough = out.rough * keep + 0.35f * a;
            out.transmission *= keep;
            out.ior = out.ior * keep + 1.5f * a;
            out.f0 = out.f0 * keep + 0.04f * a;
            out.sheen *= keep;
            out.edge *= keep;
            out.asp = out.asp * keep + a;
            out.emit *= keep;
            out.sss_scale = keep;
        }
    }
    return out;
}
