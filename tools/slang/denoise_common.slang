// Bob non-local means denoiser helper functions (matches Denoise.metal / src/render.rt).
module denoise_common;

import shared;

public float3 pixel_variances(Output p) {
    float inv = p.albedo.w;
    if (p.normal.w <= 1.0f) return float3(0.0f);
    float3 c = p.color.xyz * inv, a = p.albedo.xyz * inv, n = p.normal.xyz * inv;
    return max(p.squares.xyz * inv - float3(dot(c, c), dot(a, a), dot(n, n)), float3(0.0f)) * inv;
}

public float3 pixel_noise(Output p) {
    float3 v = pixel_variances(p);
    if (p.normal.z * p.albedo.w > 9.0f) v.x *= min(0.5f + p.albedo.w, 1.0f);
    return v;
}

public float apart(float3 p, float3 q, float vp, float vq, float k, float rel, float least) {
    float3 e = p - q;
    return (dot(e, e) - vp - min(vp, vq)) / (k * (vp + vq) + rel * (dot(p, p) + dot(q, q)) + least);
}
