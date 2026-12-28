// Bob denoiser a-trous wavelet filter pass (denoise_atrous) — Metal MSL + Vulkan SPIR-V.
import shared;
import denoise_common;

[[vk::binding(0, 0)]] ConstantBuffer<Config> cfg;
[[vk::binding(1, 0)]] StructuredBuffer<Output> pixels;
[[vk::binding(2, 0)]] StructuredBuffer<float4> src;
[[vk::binding(3, 0)]] RWStructuredBuffer<float4> dst;
[[vk::binding(4, 0)]] StructuredBuffer<float4> guides;
[[vk::binding(5, 0)]] ConstantBuffer<U32Param> spacing_buf;
[[vk::binding(6, 0)]] ConstantBuffer<U32Param> more_buf;

[shader("compute")]
[numthreads(8, 8, 1)]
void denoise_atrous(uint3 tid3 : SV_DispatchThreadID) {
    uint2 xy = tid3.xy;
    uint2 size = cfg.frame.xy;
    if (any(xy >= size)) return;
    uint i = xy.y * size.x + xy.x;
    uint spacing = spacing_buf.val;
    uint more = more_buf.val;
    Output pi = pixels[i];
    float inv = pi.albedo.w;
    float allowed = more != 0u ? guides[i].z : 1.0f;
    float4 p = src[i] * float4(1.0f, 1.0f, 1.0f, allowed);
    float3 pa = pi.albedo.xyz * inv, pn = pi.normal.xyz * inv;
    float level = 1e-4f + dot(p.xyz, p.xyz);
    float strict = (level + 2.0f * p.w) / (level + 5.0f * p.w);
    static const float taps[5] = { 0.0625f, 0.25f, 0.375f, 0.25f, 0.0625f };
    float3 sum = float3(0.0f);
    float weightSum = 0.0f, variance = 0.0f;
    for (int ty = -2; ty <= 2; ++ty) {
        for (int tx = -2; tx <= 2; ++tx) {
            int2 shift = int2(tx, ty) * int(spacing);
            uint2 at = uint2(int2(xy) + shift);
            if (any(at >= size)) continue;
            uint j = at.y * size.x + at.x;
            float d = 0.0f, count = 0.0f;
            for (int dy = -1; dy <= 1; ++dy) {
                for (int dx = -1; dx <= 1; ++dx) {
                    uint2 a = uint2(int2(xy) + int2(dx, dy));
                    uint2 b = uint2(int2(a) + shift);
                    if (any(a >= size) || any(b >= size)) continue;
                    uint ia = a.y * size.x + a.x;
                    uint ib = b.y * size.x + b.x;
                    float4 u = src[ia], v = src[ib];
                    if (more != 0u) {
                        u.w *= guides[ia].z;
                        v.w *= guides[ib].z;
                    }
                    d += apart(u.xyz, v.xyz, u.w, v.w, 0.5f, 2e-4f, 3e-6f);
                    count += 1.0f;
                }
            }
            Output pj = pixels[j];
            float invHits = pj.albedo.w;
            float s = max(apart(pa, pj.albedo.xyz * invHits, guides[i].x, guides[j].x, 2.5f, 0.0f, 0.006f),
                          apart(pn, pj.normal.xyz * invHits, guides[i].y, guides[j].y, 2.5f, 0.0f, 0.036f));
            float g = saturate(1.0f - 0.25f * max(s * strict, d / count));
            g *= g;
            g *= g * taps[tx + 2] * taps[ty + 2];
            sum += g * src[j].xyz;
            variance += g * g * src[j].w * (more != 0u ? guides[j].z : 1.0f);
            weightSum += g;
        }
    }
    float r = 1.0f / max(weightSum, 1e-30f);
    float left = variance * r * r;
    dst[i] = float4(sum * r, sqrt(left * sqrt(left * p.w)) / allowed);
}
