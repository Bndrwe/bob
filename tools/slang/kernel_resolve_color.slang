// Bob color resolve pass (resolve_color) — Metal MSL + Vulkan SPIR-V.
import shared;

[[vk::binding(0, 0)]] ConstantBuffer<Config> cfg;
[[vk::binding(1, 0)]] ConstantBuffer<F4Param> settings_buf;
[[vk::binding(2, 0)]] StructuredBuffer<Output> pixels;
[[vk::binding(3, 0)]] RWStructuredBuffer<float4> color;

[shader("compute")]
[numthreads(8, 8, 1)]
void resolve_color(uint3 tid3 : SV_DispatchThreadID) {
    uint2 p = tid3.xy;
    if (any(p >= cfg.frame.xy)) return;
    uint i = p.y * cfg.frame.x + p.x;
    Output px = pixels[i];
    float hits = px.normal.w;
    color[i] = float4(px.color.xyz / max(hits, 1.0f), hits);
}
