// Bob denoiser prepare pass (denoise_prepare) — Metal MSL + Vulkan SPIR-V.
import shared;
import denoise_common;

[[vk::binding(0, 0)]] ConstantBuffer<Config> cfg;
[[vk::binding(1, 0)]] StructuredBuffer<Output> pixels;
[[vk::binding(2, 0)]] RWStructuredBuffer<float4> light;
[[vk::binding(3, 0)]] RWStructuredBuffer<float4> paint;
[[vk::binding(4, 0)]] RWStructuredBuffer<float4> guides;

[shader("compute")]
[numthreads(8, 8, 1)]
void denoise_prepare(uint3 tid3 : SV_DispatchThreadID) {
    uint2 xy = tid3.xy;
    uint2 size = cfg.frame.xy;
    if (any(xy >= size)) return;
    uint i = xy.y * size.x + xy.x;
    Output pi = pixels[i];
    float inv = pi.albedo.w;
    float3 c = pi.color.xyz * inv;
    float3 around = float3(0.0f), sum = float3(0.0f), mean = float3(0.0f);
    for (int dy = -1; dy <= 1; ++dy) {
        for (int dx = -1; dx <= 1; ++dx) {
            uint2 q = uint2(int2(xy) + int2(dx, dy));
            if (any(q >= size)) continue;
            uint j = q.y * size.x + q.x;
            Output pj = pixels[j];
            sum += pixel_noise(pj);
            float3 u = pj.color.xyz * pj.albedo.w;
            mean += u;
            if (dx != 0 || dy != 0) around = max(around, u);
        }
    }
    float3 own = pixel_noise(pi);
    float3 limit = 2.0f * around + 0.02f;
    float3 cut = select((c > limit) && (float3(2.0f * sqrt(own.x)) > c), limit, c);
    float s = lum(cut) / max(lum(c), 1e-30f);
    float3 v = max(own, sum / 9.0f);
    light[i] = float4(cut, v.x * s * s);
    paint[i] = float4(pi.albedo.xyz * inv, v.y);
    float share = sum.x / 9.0f;
    share /= share + dot(mean, mean) / 81.0f + 1e-4f;
    guides[i] = float4(v.yz, 1.0f + 2.5f * saturate((share - 0.07f) * 20.0f) / (1.0f + 20000.0f * (v.y + v.z)), 0.0f);
}
