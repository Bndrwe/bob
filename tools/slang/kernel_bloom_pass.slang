// Bob separable box-blur bloom pass (bloom_pass) — Metal MSL + Vulkan SPIR-V.
import shared;

[[vk::binding(0, 0)]] ConstantBuffer<Config> cfg;
[[vk::binding(1, 0)]] ConstantBuffer<F4Param> settings_buf;
[[vk::binding(2, 0)]] StructuredBuffer<float4> source;
[[vk::binding(3, 0)]] RWStructuredBuffer<float4> dest;
[[vk::binding(4, 0)]] RWStructuredBuffer<float4> color;
[[vk::binding(5, 0)]] ConstantBuffer<U32Param> pass_buf;

[shader("compute")]
[numthreads(8, 8, 1)]
void bloom_pass(uint3 tid3 : SV_DispatchThreadID) {
    uint2 p = tid3.xy;
    if (any(p >= cfg.frame.xy)) return;
    uint pass = pass_buf.val;
    uint level = pass / 4u;
    uint radius = max(cfg.frame.y / 360u, 1u) << (level * 2u);
    bool vertical = (pass & 1u) != 0u;
    uint pos = vertical ? p.y : p.x;
    uint len = vertical ? cfg.frame.y : cfg.frame.x;
    uint stride = vertical ? cfg.frame.x : 1u;
    uint i = p.y * cfg.frame.x + p.x;
    uint start = min(pos, radius);
    uint count = start + 1u + min(len - 1u - pos, radius);
    uint j = i - start * stride;
    float3 sum = float3(0.0f);
    for (uint k = 0u; k < count; ++k, j += stride) sum += source[j].xyz;
    float3 blurred = sum / float(count);
    dest[i] = float4(blurred, 0.0f);
    if ((pass & 3u) == 3u) {
        float weight = level == 0u ? 0.55f : (level == 1u ? 0.30f : 0.15f);
        color[i] += float4(blurred * (weight * saturate(settings_buf.val.z)), 0.0f);
    }
}
