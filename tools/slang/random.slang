// Owen-scrambled Sobol pairs + persistent PCG64 stream matching Bob CPU (math.rs).
module random;

public uint hash32(uint x) {
    x = (x ^ (x >> 16u)) * 0x7feb352du;
    x = (x ^ (x >> 15u)) * 0x846ca68bu;
    return x ^ (x >> 16u);
}

public uint scramble(uint v, uint seed) {
    v += seed;
    v ^= v * 0x6c50b47cu;
    v ^= v * 0xb82f1e52u;
    v ^= v * 0xc7afe638u;
    return v ^ (v * 0x8d22f6e6u);
}

public struct Rng {
    public uint64_t state;
    public uint64_t inc;
    public uint key;
    public uint idx;
    public uint dim;
    public uint next;

    [mutating]
    public void init(uint2 raw, uint pixel, uint first, uint2 saved) {
        uint64_t seed = ((uint64_t(raw.y) << 32u) | uint64_t(raw.x)) * 0x9E3779B97F4A7C15ull ^ uint64_t(pixel);
        inc = 2ull * (uint64_t(pixel) + 1ull) + 1ull;
        key = uint(seed ^ (seed >> 32u));
        state = (first == 0u) ? (inc + seed) * 6364136223846793005ull + inc
                              : (uint64_t(saved.y) << 32u) | uint64_t(saved.x);
        idx = 0u;
        dim = 0u;
        next = 0u;
    }

    [mutating]
    public void start(uint sampleIndex) {
        idx = sampleIndex;
        dim = 0u;
    }

    [mutating]
    public float f() {
        uint u;
        if (dim < 24u) {
            uint d = dim;
            dim = dim + 1u;
            if ((d & 1u) != 0u) {
                u = next;
            } else {
                uint ps = hash32(key ^ hash32(d));
                uint z = reversebits(scramble(reversebits(idx), ps));
                uint y = z;
                y ^= (y >> 1u) & 0x55555555u;
                y ^= (y >> 2u) & 0x33333333u;
                y ^= (y >> 4u) & 0x0f0f0f0fu;
                y ^= (y >> 8u) & 0x00ff00ffu;
                y ^= y >> 16u;
                next = reversebits(scramble(y, hash32(ps ^ 0x5bd1e995u)));
                u = reversebits(scramble(z, hash32(ps)));
            }
        } else {
            uint64_t old = state;
            state = old * 6364136223846793005ull + inc;
            uint x = uint(((old >> 18u) ^ old) >> 27u);
            uint r = uint(old >> 59u);
            u = (x >> r) | (x << ((32u - r) & 31u));
        }
        return min(float(u) * 2.3283064365386963e-10f, asfloat(0x3f7fffffu));
    }

    [mutating]
    public float2 pair() {
        float x = f();
        return float2(x, f());
    }
};
