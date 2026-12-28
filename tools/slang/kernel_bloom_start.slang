// Bob bloom threshold pass (bloom_start) — Metal MSL + Vulkan SPIR-V.
import shared;

[[vk::binding(0, 0)]] ConstantBuffer<Config> cfg;
[[vk::binding(1, 0)]] ConstantBuffer<F4Param> settings_buf;
[[vk::binding(2, 0)]] RWStructuredBuffer<float4> color;
[[vk::binding(3, 0)]] RWStructuredBuffer<float4> bright;

[shader("compute")]
[numthreads(8, 8, 1)]
void bloom_start(uint3 tid3 : SV_DispatchThreadID) {
    uint2 p = tid3.xy;
    if (any(p >= cfg.frame.xy)) return;
    uint i = p.y * cfg.frame.x + p.x;
    float4 settings = settings_buf.val;
    float3 c = color[i].xyz;
    float peak = max3(c);
    float3 b = c * (max(peak - 1.0f / settings.x, 0.0f) / max(peak, 1e-9f));
    bright[i] = float4(b, 0.0f);
    color[i] = float4(c - saturate(settings.z) * b, 1.0f);
}
