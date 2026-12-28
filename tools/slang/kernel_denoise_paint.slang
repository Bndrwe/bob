// Bob denoiser albedo demodulation/remodulation pass (denoise_paint) — Metal MSL + Vulkan SPIR-V.
import shared;

[[vk::binding(0, 0)]] ConstantBuffer<Config> cfg;
[[vk::binding(1, 0)]] StructuredBuffer<Output> pixels;
[[vk::binding(2, 0)]] RWStructuredBuffer<float4> light;
[[vk::binding(3, 0)]] StructuredBuffer<float4> paint;
[[vk::binding(4, 0)]] StructuredBuffer<float4> guides_unused;
[[vk::binding(5, 0)]] ConstantBuffer<U32Param> restore_buf;

[shader("compute")]
[numthreads(8, 8, 1)]
void denoise_paint(uint3 tid3 : SV_DispatchThreadID) {
    uint2 xy = tid3.xy;
    if (any(xy >= cfg.frame.xy)) return;
    uint i = xy.y * cfg.frame.x + xy.x;
    float3 a = paint[i].xyz + 0.2f;
    float4 li = light[i];
    if (restore_buf.val != 0u) {
        light[i] = float4(li.xyz * a, pixels[i].normal.w);
    } else {
        float3 r = 1.0f / a;
        light[i] = float4(li.xyz * r, li.w * dot(r, r) / 3.0f);
    }
}
