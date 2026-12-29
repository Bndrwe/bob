// Bob post-processing helper functions (lens, grain, AgX & ACES tone mapping).
module finish_common;

import shared;
import materials;

public float finish_grain(uint2 p, uint2 seed) {
    uint64_t z = uint64_t(seed.x) | (uint64_t(seed.y) << 32u);
    return mat_hash(int64_t(p.x), int64_t(p.y), int64_t(z));
}

public float finish_bilinear(StructuredBuffer<float4> color, uint2 size, float2 uv, uint ch) {
    float2 xy = clamp(uv - 0.5f, float2(0.0f), float2(size) - 1.001f);
    uint2 lo = uint2(xy), hi = min(lo + 1u, size - 1u);
    float2 t = xy - float2(lo);
    uint top = lo.y * size.x, bottom = hi.y * size.x;
    return lerp(lerp(color[top + lo.x][ch], color[top + hi.x][ch], t.x),
                lerp(color[bottom + lo.x][ch], color[bottom + hi.x][ch], t.x), t.y);
}

public float3 finish_lens(Config cfg, StructuredBuffer<float4> color, uint2 p, float k) {
    float2 center = float2(cfg.frame.xy) * 0.5f;
    float2 delta = float2(p) + 0.5f - center;
    float t = 1.0f + dot(delta, delta) / (center.y * center.y) * cfg.pos.w * cfg.pos.w;
    float v = lerp(1.0f, 1.0f / (t * t), k);
    v *= 1.0f + k * 0.08f * (finish_grain(p, cfg.options.xy) - 0.5f);
    float e = k * 0.002f;
    float r = finish_bilinear(color, cfg.frame.xy, center + delta * (1.0f + e), 0u);
    float g = color[p.y * cfg.frame.x + p.x].y;
    float b = finish_bilinear(color, cfg.frame.xy, center + delta * (1.0f - e), 2u);
    return float3(r, g, b) * v;
}

public float3 finish_agx(float3 c) {
    float3 x = float3(dot(c, float3(0.8425f, 0.0784f, 0.0792f)),
                      dot(c, float3(0.0423f, 0.8785f, 0.0792f)),
                      dot(c, float3(0.0424f, 0.0784f, 0.8791f)));
    float3 v = saturate((log(max(x, float3(1e-10f))) * 1.442695f + 12.47393f) / 16.5f);
    float3 v2 = v * v, v4 = v2 * v2;
    float3 q = 15.5f * v4 * v2 - 40.14f * v4 * v + 31.96f * v4 - 6.868f * v2 * v
             + 0.4298f * v2 + 0.1191f * v - 0.00232f;
    float3 o = saturate(float3(dot(q, float3( 1.1969f, -0.0980f, -0.0990f)),
                               dot(q, float3(-0.0529f,  1.1519f, -0.0990f)),
                               dot(q, float3(-0.0530f, -0.0980f,  1.1511f))));
    // Clean filmic AgX look: rich shadow contrast + natural highlight desaturation (no chalky rock / neon green).
    o = pow(o, float3(1.18f));
    float luma = dot(o, float3(0.2126f, 0.7152f, 0.0722f));
    o = saturate(float3(luma) + (o - float3(luma)) * 1.14f);
    return pow(o, float3(2.2f));
}

public float3 finish_tone(float3 c, uint tone) {
    if (tone == 1u) return finish_agx(c);
    if (tone == 2u) return saturate(1.0f - exp(-1.2f * c));
    if (tone >= 3u && tone != 6u) return saturate(c);
    float3 x = min(c * 0.8f, float3(8.0f));
    float3 aces = saturate(x * (2.51f * x + 0.03f) / (x * (2.43f * x + 0.59f) + 0.14f));
    return tone == 6u ? 0.5f * (aces + finish_agx(0.18f * pow(6.0f * max(c, float3(0.0f)), float3(1.3f)))) : aces;
}
