// Bob final tonemap, sRGB encode & RGBA8 pack pass (finish_image) — Metal MSL + Vulkan SPIR-V.
import shared;
import finish_common;

[[vk::binding(0, 0)]] ConstantBuffer<Config> cfg;
[[vk::binding(1, 0)]] ConstantBuffer<F4Param> settings_buf;
[[vk::binding(2, 0)]] StructuredBuffer<float4> color;
[[vk::binding(3, 0)]] RWStructuredBuffer<uint> out_rgba;

[shader("compute")]
[numthreads(8, 8, 1)]
void finish_image(uint3 tid3 : SV_DispatchThreadID) {
    uint2 p = tid3.xy;
    if (any(p >= cfg.frame.xy)) return;
    uint i = p.y * cfg.frame.x + p.x;
    Config c_cfg = cfg;
    float4 settings = settings_buf.val;
    float3 c = settings.w > 0.0f ? finish_lens(c_cfg, color, p, settings.w) : color[i].xyz;
    float3 t = finish_tone(c * settings.x, uint(settings.y));
    float3 srgb = select(t <= float3(0.0031308f),
                         12.92f * t,
                         1.055f * pow(t, float3(1.0f / 2.4f)) - 0.055f);
    uint3 rgb = uint3(saturate(srgb) * 255.0f + 0.5f);
    uint alpha = c_cfg.options.w != 0u
        ? (uint(color[i].w) * 255u + c_cfg.frame.z / 2u) / c_cfg.frame.z
        : 255u;
    out_rgba[i] = (rgb.x & 255u) | ((rgb.y & 255u) << 8u) | ((rgb.z & 255u) << 16u) | ((alpha & 255u) << 24u);
}
