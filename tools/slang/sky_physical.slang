// Bob canonical physical sky model (Rayleigh + light Mie + sun disk + cool hemisphere sky fill + warm ground bounce).
// Shared across Metal MSL and Vulkan SPIR-V; matches CPU parity in src/render.rt without changing World/RawMat ABI.
module sky_physical;

import shared;

// Kasten-Young spherical-shell atmospheric transmittance toward elevation cosine z.
public float3 sky_physical_tr(World w, float z, float k) {
    float elevation = max(z, 0.0f) * 800.0f;
    float airMass = 1601.0f / (sqrt(elevation * elevation + 1601.0f) + elevation);
    float3 scatter = float3(0.046f, 0.108f, 0.265f) + 0.023f * w.horizon.w;
    return exp(-airMass * (scatter * k + float3(0.03f, 0.035f, 0.002f)));
}

// Complete physical sky evaluation for direction d (unit vector):
// 1) Rayleigh + light Henyey-Greenstein Mie scattering
// 2) Cool azure hemisphere sky fill in shadows (z >= 0)
// 3) Energy-bounded physical sun disk + warm grazing Mie aureole (z >= 0)
// 4) Warm sunlit earth ground bounce (z < 0)
public float3 sky_physical_eval(World w, float3 d) {
    float z = d.z;
    float3 s = w.sun.xyz;
    float cg = clamp(dot(d, s), -1.0f, 1.0f);
    float day = smoothstep(-0.12f, 0.0f, s.z);
    float f = w.top.w * day;
    float mie = 0.021f * max(w.horizon.w, 0.0f);
    float hg = max(1.5776f - 1.52f * cg, 1e-4f);
    float pm = mie * 0.0337f / (hg * sqrt(hg));
    float3 rayleigh = float3(0.046f, 0.108f, 0.265f);
    float3 scatter = rayleigh * (0.0597f * (1.0f + cg * cg)) + pm;
    float3 extinction = rayleigh + mie * 1.1f;
    float3 tv = sky_physical_tr(w, z, 1.0f);
    float zp = saturate(z);
    float k = 1.0f - zp;
    float3 duskTr = sky_physical_tr(w, s.z, 0.15f);
    float3 ts = sky_physical_tr(w, s.z, k * k * k * k) + 0.2f * duskTr;
    float3 c = (scatter / extinction) * (1.0f - tv) * ts * (4.0f * w.sun.w * f);
    float3 sunTint = duskTr * duskTr * duskTr;

    if (z >= 0.0f) {
        // Cool azure hemisphere sky fill (strongest overhead and away from sun)
        float zen = sqrt(zp);
        float anti = 0.55f + 0.45f * saturate(0.5f - 0.5f * cg);
        float3 fill = lerp(float3(0.46f, 0.66f, 0.96f), float3(0.24f, 0.48f, 0.96f), zen)
                    * (f * 0.28f * anti * (0.35f + 0.65f * zen));

        // Physical sun disk + warm grazing Mie aureole
        float cgp = saturate(cg);
        float p = cgp * cgp; p *= p; p *= p; p *= p; p *= p; // cg^32
        float glow = p * 0.32f + (p * p * p) * 0.80f + smoothstep(0.99978f, 0.99993f, cgp) * 2.4f;
        float3 disk = sunTint * (glow * saturate(z * 25.0f) * w.sun.w * f * 0.42f);
        return c + fill + disk;
    }

    // Warm sunlit earth ground bounce for lower hemisphere
    float3 earth = lerp(float3(0.44f, 0.31f, 0.19f), w.bottom.xyz, 0.35f);
    float3 warmBounce = earth * (sunTint * (w.sun.w * 0.28f) + float3(0.08f, 0.11f, 0.17f)) * f;
    float3 lower = lerp(w.bottom.xyz * lum(c), warmBounce, 0.75f * day);
    return lerp(c, lower, sqrt(saturate(-z)));
}
