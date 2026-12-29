// ============================================================================
// Aethera Procedural Material Surface Research — Worker C
// Procedural Parallax Occlusion Mapping & Soft Local Self-Shadowing
//
// References & License Attribution (Clean-Room Mathematical Implementation):
//   1. Natalya Tatarchuk (2006), "Dynamic Parallax Occlusion Mapping with
//      Approximate Soft Shadows", ACM I3D 2006 & GPU Gems 3 Ch. 18 (public
//      algorithm; clean-room Slang implementation).
//   2. Tomomichi Kaneko et al. (2001), "Detailed Shape Representation with
//      Parallax Mapping", ICAT 2001 (public algorithm).
//   3. Terry Welsh (2004), "Parallax Mapping with Offset Limiting", Infiscape
//      Tech Report (public algorithm).
//   4. Fabio Policarpo, Manuel M. Oliveira, Joao L. D. Comba (2005),
//      "Real-Time Relief Mapping on Arbitrary Polygonal Surfaces", I3D 2005
//      (binary search refinement; public algorithm).
//   5. Art Tevs, Ivo Ihrke, Hans-Peter Seidel (2008), "Maximum Mipmaps for
//      Fast, Accurate, and Scalable Dynamic Height Field Rendering", I3D 2008
//      (conservative max-height mip hierarchy; public algorithm).
//
// Code License: MIT / Apache-2.0 (Bob / Aethera Research PoC, zero external
// textures, zero copyleft/non-commercial dependencies).
// Targets: Metal MSL (macOS arm64), SPIR-V / HLSL / DXIL (D3D12 Windows x64).
// ============================================================================

module procedural_pom;

public static const float POM_PI = 3.14159265358979323846f;
public static const float POM_EPS = 1e-5f;
public static const uint  POM_CACHE_MAX_MIPS = 12u;

// ============================================================================
// 1. Procedural Height Field Interface (Zero External Textures)
// ============================================================================

/// Any procedural height field (noise, brickwork, bark, fabric, analytical)
/// implements IHeightField. Height h(uv) in [0, 1]: 1.0 = top reference plane,
/// 0.0 = maximum recessed depth (height_scale in UV units).
public interface IHeightField {
    float sample_height(float2 uv);
    float sample_height_lod(float2 uv, float lod);
};

// ============================================================================
// 2. Parameters & Result Structures
// ============================================================================

public struct PomParams {
    public float height_scale;       // Max recession depth in UV units (e.g. 0.05)
    public uint  min_steps;          // Linear march steps at N.V = 1.0 (default 8)
    public uint  max_steps;          // Linear march steps at grazing (default 48)
    public float grazing_fade_start; // N.V below which parallax starts fading (e.g. 0.20; <=0 disables)
    public float grazing_fade_end;   // N.V at which parallax fades to 0 (e.g. 0.05)
    public float max_parallax_ratio; // Optional clamp on |V.xy / V.z| (<=0 disables clamp)
    public uint  binary_steps;       // Binary refinement iterations for Variants C/D/E (default 5)
    public uint  shadow_min_steps;   // Shadow march steps at N.L = 1.0 (default 8)
    public uint  shadow_max_steps;   // Shadow march steps at grazing L (default 16)
    public float shadow_softness;    // Soft penumbra scale (Tatarchuk 2006, default 2.0)
    public float shadow_bias;        // Self-intersection bias in height units (default 0.005)
};

public PomParams pom_default_params(float height_scale) {
    PomParams p;
    p.height_scale       = height_scale;
    p.min_steps          = 8u;
    p.max_steps          = 48u;
    p.grazing_fade_start = 0.20f;
    p.grazing_fade_end   = 0.05f;
    p.max_parallax_ratio = 0.0f;
    p.binary_steps       = 5u;
    p.shadow_min_steps   = 8u;
    p.shadow_max_steps   = 16u;
    p.shadow_softness    = 2.0f;
    p.shadow_bias        = 0.005f;
    return p;
}

public struct PomResult {
    public float2 displaced_uv;   // Final displaced UV coordinate
    public float  hit_depth;      // Intersection depth in [0, 1] (0 = top, 1 = bottom)
    public float  hit_height;     // Height at displaced_uv in [0, 1]
    public float  visibility;     // Direct-light self-shadow visibility in [0, 1] (1 = fully lit)
    public float  grazing_weight; // Applied grazing fade factor in [0, 1]
    public uint   field_evals;    // Direct procedural IHeightField evaluations performed
    public uint   cache_lookups;  // Cached GPU height-mip lookups performed (Variant E)
    public uint   steps_taken;    // Linear march steps taken
};

// ============================================================================
// 3. Internal Helpers (Grazing Fade & Tangent-Space Ray Vector)
// ============================================================================

public float pom_grazing_fade(float ndotv, float fade_start, float fade_end) {
    if (fade_start <= 0.0f || fade_start <= fade_end) {
        return 1.0f;
    }
    float t = saturate((ndotv - fade_end) / max(fade_start - fade_end, POM_EPS));
    return t * t * (3.0f - 2.0f * t);
}

public float2 pom_parallax_span(float3 view_ts, PomParams params, out float grazing_w) {
    float vz = max(view_ts.z, POM_EPS);
    grazing_w = pom_grazing_fade(vz, params.grazing_fade_start, params.grazing_fade_end);
    float2 ratio = view_ts.xy / vz;
    if (params.max_parallax_ratio > 0.0f) {
        float rlen = length(ratio);
        if (rlen > params.max_parallax_ratio) {
            ratio *= (params.max_parallax_ratio / rlen);
        }
    }
    return ratio * (params.height_scale * grazing_w);
}

public uint pom_adaptive_step_count(float ndotv, uint min_steps, uint max_steps) {
    float f = lerp(float(max_steps), float(min_steps), saturate(ndotv));
    return max(1u, uint(round(f)));
}

// ============================================================================
// 4. Variant (a): Simple Parallax Mapping (1-Step Offset)
//    Kaneko et al. 2001 / Welsh 2004
// ============================================================================

public PomResult pom_simple<F : IHeightField>(
    F field,
    float2 uv,
    float3 view_ts,
    PomParams params
) {
    PomResult res;
    res.visibility    = 1.0f;
    res.cache_lookups = 0u;
    res.steps_taken   = 1u;

    float gw = 1.0f;
    float2 span = pom_parallax_span(view_ts, params, gw);
    res.grazing_weight = gw;

    float h0 = saturate(field.sample_height(uv));
    float d0 = 1.0f - h0;

    res.displaced_uv = uv - span * d0;
    res.hit_depth    = d0;
    res.hit_height   = h0;
    res.field_evals  = 1u;
    return res;
}

// ============================================================================
// 5. Variant (b): Adaptive POM (Dynamic 8..48 Steps + Grazing Fade + Secant)
//    Tatarchuk I3D 2006 / GPU Gems 3 Ch. 18
// ============================================================================

public PomResult pom_adaptive<F : IHeightField>(
    F field,
    float2 uv,
    float3 view_ts,
    PomParams params
) {
    PomResult res;
    res.visibility    = 1.0f;
    res.cache_lookups = 0u;

    float gw = 1.0f;
    float2 span = pom_parallax_span(view_ts, params, gw);
    res.grazing_weight = gw;

    if (gw <= 1e-4f || params.height_scale <= 0.0f) {
        float h0 = saturate(field.sample_height(uv));
        res.displaced_uv = uv;
        res.hit_depth    = 1.0f - h0;
        res.hit_height   = h0;
        res.field_evals  = 1u;
        res.steps_taken  = 0u;
        return res;
    }

    uint num_steps = pom_adaptive_step_count(view_ts.z, params.min_steps, params.max_steps);
    float layer_step = 1.0f / float(num_steps);
    float2 delta_uv = span * layer_step;

    float curr_layer_depth = 0.0f;
    float2 curr_uv = uv;
    float curr_h = saturate(field.sample_height(curr_uv));
    float curr_surface_depth = 1.0f - curr_h;
    uint evals = 1u;
    uint steps = 0u;

    float prev_layer_depth = 0.0f;
    float prev_surface_depth = curr_surface_depth;
    float2 prev_uv = curr_uv;

    [loop]
    while (curr_layer_depth < curr_surface_depth && steps < num_steps) {
        prev_layer_depth   = curr_layer_depth;
        prev_surface_depth = curr_surface_depth;
        prev_uv            = curr_uv;

        curr_uv          -= delta_uv;
        curr_layer_depth += layer_step;
        curr_h            = saturate(field.sample_height(curr_uv));
        curr_surface_depth = 1.0f - curr_h;
        evals += 1u;
        steps += 1u;
    }

    // Secant (linear) interpolation between last miss and first hit (Tatarchuk 2006)
    float after_diff  = curr_surface_depth - curr_layer_depth;   // <= 0
    float before_diff = prev_surface_depth - prev_layer_depth;   // > 0
    float denom = before_diff - after_diff;
    float weight = (denom > POM_EPS) ? saturate(before_diff / denom) : 0.0f;

    float2 final_uv    = lerp(prev_uv, curr_uv, weight);
    float  final_depth = lerp(prev_layer_depth, curr_layer_depth, weight);

    res.displaced_uv = final_uv;
    res.hit_depth    = saturate(final_depth);
    res.hit_height   = saturate(1.0f - final_depth);
    res.field_evals  = evals;
    res.steps_taken  = steps;
    return res;
}

// ============================================================================
// 6. Variant (c): Adaptive POM + 5-Step Binary Refinement + Linear Interp
//    Tatarchuk 2006 + Policarpo et al. 2005
// ============================================================================

public PomResult pom_adaptive_binary<F : IHeightField>(
    F field,
    float2 uv,
    float3 view_ts,
    PomParams params
) {
    PomResult res;
    res.visibility    = 1.0f;
    res.cache_lookups = 0u;

    float gw = 1.0f;
    float2 span = pom_parallax_span(view_ts, params, gw);
    res.grazing_weight = gw;

    if (gw <= 1e-4f || params.height_scale <= 0.0f) {
        float h0 = saturate(field.sample_height(uv));
        res.displaced_uv = uv;
        res.hit_depth    = 1.0f - h0;
        res.hit_height   = h0;
        res.field_evals  = 1u;
        res.steps_taken  = 0u;
        return res;
    }

    uint num_steps = pom_adaptive_step_count(view_ts.z, params.min_steps, params.max_steps);
    float layer_step = 1.0f / float(num_steps);
    float2 delta_uv = span * layer_step;

    float curr_layer_depth = 0.0f;
    float2 curr_uv = uv;
    float curr_h = saturate(field.sample_height(curr_uv));
    float curr_surface_depth = 1.0f - curr_h;
    uint evals = 1u;
    uint steps = 0u;

    float prev_layer_depth = 0.0f;
    float prev_surface_depth = curr_surface_depth;
    float2 prev_uv = curr_uv;

    [loop]
    while (curr_layer_depth < curr_surface_depth && steps < num_steps) {
        prev_layer_depth   = curr_layer_depth;
        prev_surface_depth = curr_surface_depth;
        prev_uv            = curr_uv;

        curr_uv          -= delta_uv;
        curr_layer_depth += layer_step;
        curr_h            = saturate(field.sample_height(curr_uv));
        curr_surface_depth = 1.0f - curr_h;
        evals += 1u;
        steps += 1u;
    }

    // Binary search refinement over bracket [prev, curr] (5 steps by default)
    float lo_t = prev_layer_depth;
    float hi_t = curr_layer_depth;
    float lo_sd = prev_surface_depth;
    float hi_sd = curr_surface_depth;
    float2 lo_uv = prev_uv;
    float2 hi_uv = curr_uv;

    if (steps > 0u && curr_layer_depth >= curr_surface_depth) {
        uint bsteps = params.binary_steps;
        [loop]
        for (uint b = 0u; b < bsteps; ++b) {
            float  mid_t  = 0.5f * (lo_t + hi_t);
            float2 mid_uv = 0.5f * (lo_uv + hi_uv);
            float  mid_sd = 1.0f - saturate(field.sample_height(mid_uv));
            evals += 1u;

            if (mid_t < mid_sd) {
                lo_t  = mid_t;
                lo_sd = mid_sd;
                lo_uv = mid_uv;
            } else {
                hi_t  = mid_t;
                hi_sd = mid_sd;
                hi_uv = mid_uv;
            }
        }
    }

    // Final linear (secant) interpolation inside refined bracket
    float after_diff  = hi_sd - hi_t;
    float before_diff = lo_sd - lo_t;
    float denom = before_diff - after_diff;
    float weight = (denom > POM_EPS) ? saturate(before_diff / denom) : 0.5f;

    float2 final_uv    = lerp(lo_uv, hi_uv, weight);
    float  final_depth = lerp(lo_t, hi_t, weight);

    res.displaced_uv = final_uv;
    res.hit_depth    = saturate(final_depth);
    res.hit_height   = saturate(1.0f - final_depth);
    res.field_evals  = evals;
    res.steps_taken  = steps;
    return res;
}

// ============================================================================
// 7. Variant (d): POM + Soft Local Self-Shadowing (Adaptive 8..16 Shadow Steps)
//    Tatarchuk I3D 2006 — Physically bounded horizon occlusion, no exaggerated AO
// ============================================================================

public float pom_eval_soft_shadow<F : IHeightField>(
    F field,
    float2 hit_uv,
    float hit_height,
    float3 light_ts,
    PomParams params,
    inout uint field_evals
) {
    if (light_ts.z <= POM_EPS) {
        return 0.0f;
    }
    float remaining_h = 1.0f - hit_height - params.shadow_bias;
    if (remaining_h <= POM_EPS || params.height_scale <= 0.0f) {
        return 1.0f;
    }

    uint shadow_steps = pom_adaptive_step_count(
        light_ts.z,
        params.shadow_min_steps,
        params.shadow_max_steps
    );

    float2 light_ratio = light_ts.xy / max(light_ts.z, POM_EPS);
    if (params.max_parallax_ratio > 0.0f) {
        float rlen = length(light_ratio);
        if (rlen > params.max_parallax_ratio) {
            light_ratio *= (params.max_parallax_ratio / rlen);
        }
    }

    float2 shadow_span = light_ratio * (params.height_scale * remaining_h);
    float  step_frac   = 1.0f / float(shadow_steps);
    float2 delta_uv    = shadow_span * step_frac;
    float  delta_h     = remaining_h * step_frac;

    float2 sample_uv = hit_uv;
    float  ray_h     = hit_height + params.shadow_bias;
    float  max_occ   = 0.0f;

    [loop]
    for (uint s = 1u; s <= shadow_steps; ++s) {
        sample_uv += delta_uv;
        ray_h     += delta_h;
        float h = saturate(field.sample_height(sample_uv));
        field_evals += 1u;

        if (h > ray_h) {
            // Tatarchuk distance-attenuated soft horizon occlusion:
            // closer peaks cast crisper shadows; distant ridges soften naturally.
            float t = float(s) * step_frac;
            float partial_occ = (h - ray_h) * (1.0f - t) * params.shadow_softness;
            max_occ = max(max_occ, partial_occ);
        }
    }

    return saturate(1.0f - max_occ);
}

public PomResult pom_self_shadow<F : IHeightField>(
    F field,
    float2 uv,
    float3 view_ts,
    float3 light_ts,
    PomParams params
) {
    PomResult res = pom_adaptive_binary(field, uv, view_ts, params);
    uint evals = res.field_evals;
    res.visibility = pom_eval_soft_shadow(
        field,
        res.displaced_uv,
        res.hit_height,
        light_ts,
        params,
        evals
    );
    res.field_evals = evals;
    return res;
}

// ============================================================================
// 8. Variant (e): Hybrid GPU Height Cache + Conservative Max-Height Mip Pyramid
//    Tevs et al. 2008 + Tatarchuk 2006 (Zero External Textures — Buffer Pyramid)
// ============================================================================

public struct HeightCacheDesc {
    public uint   base_size;                     // Power-of-two base resolution (e.g. 256)
    public uint   mip_count;                     // Number of mip levels <= POM_CACHE_MAX_MIPS
    public uint   mip_offsets[POM_CACHE_MAX_MIPS]; // Flat buffer start index per mip level
    public float2 uv_origin;                     // UV tile origin
    public float2 uv_extent;                     // UV tile extent (default (1, 1))
};

public uint height_cache_mip_dim(uint base_size, uint mip) {
    return max(1u, base_size >> mip);
}

public float height_cache_sample_bilinear(
    StructuredBuffer<float> pyramid,
    HeightCacheDesc desc,
    float2 uv,
    uint mip
) {
    uint clamped_mip = min(mip, desc.mip_count - 1u);
    uint dim = height_cache_mip_dim(desc.base_size, clamped_mip);
    uint offset = desc.mip_offsets[clamped_mip];

    float2 local_uv = frac((uv - desc.uv_origin) / max(desc.uv_extent, float2(POM_EPS)));
    float2 fcoord = local_uv * float(dim) - 0.5f;
    int2 i0 = int2(floor(fcoord));
    float2 f = frac(fcoord);

    uint mask = dim - 1u;
    uint x0 = uint(i0.x) & mask;
    uint y0 = uint(i0.y) & mask;
    uint x1 = (x0 + 1u) & mask;
    uint y1 = (y0 + 1u) & mask;

    float h00 = pyramid[offset + y0 * dim + x0];
    float h10 = pyramid[offset + y0 * dim + x1];
    float h01 = pyramid[offset + y1 * dim + x0];
    float h11 = pyramid[offset + y1 * dim + x1];

    float hx0 = lerp(h00, h10, f.x);
    float hx1 = lerp(h01, h11, f.x);
    return saturate(lerp(hx0, hx1, f.y));
}

public float height_cache_sample_max_cell(
    StructuredBuffer<float> pyramid,
    HeightCacheDesc desc,
    float2 uv,
    uint mip
) {
    uint clamped_mip = min(mip, desc.mip_count - 1u);
    uint dim = height_cache_mip_dim(desc.base_size, clamped_mip);
    uint offset = desc.mip_offsets[clamped_mip];
    float2 local_uv = frac((uv - desc.uv_origin) / max(desc.uv_extent, float2(POM_EPS)));
    uint x = min(uint(local_uv.x * float(dim)), dim - 1u);
    uint y = min(uint(local_uv.y * float(dim)), dim - 1u);
    return saturate(pyramid[offset + y * dim + x]);
}

/// Hybrid GPU Height Cache + Mip Hierarchy POM:
/// - Phase 1 (Coarse Mip-Assisted Linear March): marches through the cached
///   height pyramid using mip selection based on step footprint (0 direct
///   procedural evaluations).
/// - Phase 2 (Direct Procedural Binary Refinement): refines the bracketed hit
///   with `binary_steps` direct evaluations of `field` (or 0 if pure cached).
/// - Phase 3 (Cached Soft Shadow March): optionally evaluates soft self-shadow
///   against the cached mip0 heightfield (0 direct procedural evals).
public PomResult pom_hybrid_cached<F : IHeightField>(
    F field,
    StructuredBuffer<float> cache_pyramid,
    HeightCacheDesc cache_desc,
    float2 uv,
    float3 view_ts,
    float3 light_ts,
    PomParams params,
    bool direct_refine,
    bool compute_shadow
) {
    PomResult res;
    res.visibility    = 1.0f;
    res.field_evals   = 0u;
    res.cache_lookups = 0u;
    res.steps_taken   = 0u;

    float gw = 1.0f;
    float2 span = pom_parallax_span(view_ts, params, gw);
    res.grazing_weight = gw;

    if (gw <= 1e-4f || params.height_scale <= 0.0f) {
        float h0 = height_cache_sample_bilinear(cache_pyramid, cache_desc, uv, 0u);
        res.displaced_uv  = uv;
        res.hit_depth     = 1.0f - h0;
        res.hit_height    = h0;
        res.cache_lookups = 1u;
        return res;
    }

    uint num_steps = pom_adaptive_step_count(view_ts.z, params.min_steps, params.max_steps);
    float layer_step = 1.0f / float(num_steps);
    float2 delta_uv = span * layer_step;

    // Choose coarse mip level from UV step footprint relative to base_size
    float step_texels = length(delta_uv / max(cache_desc.uv_extent, float2(POM_EPS))) * float(cache_desc.base_size);
    uint coarse_mip = (step_texels > 2.0f)
        ? min(uint(floor(log2(step_texels))), cache_desc.mip_count - 1u)
        : 0u;

    // Start at mip0 so boundary texels inside a recessed feature never falsely terminate at step 0
    float curr_layer_depth = 0.0f;
    float2 curr_uv = uv;
    float curr_h = height_cache_sample_bilinear(cache_pyramid, cache_desc, curr_uv, 0u);
    float curr_sd = 1.0f - curr_h;
    uint lookups = 1u;
    uint steps = 0u;

    float prev_layer_depth = 0.0f;
    float prev_sd = curr_sd;
    float2 prev_uv = curr_uv;

    [loop]
    while (curr_layer_depth < curr_sd && steps < num_steps) {
        prev_layer_depth = curr_layer_depth;
        prev_sd          = curr_sd;
        prev_uv          = curr_uv;

        curr_uv          -= delta_uv;
        curr_layer_depth += layer_step;
        float h_mip = (coarse_mip > 0u)
            ? height_cache_sample_max_cell(cache_pyramid, cache_desc, curr_uv, coarse_mip)
            : height_cache_sample_bilinear(cache_pyramid, cache_desc, curr_uv, 0u);
        lookups += 1u;
        steps   += 1u;

        // If conservative max-mip indicates potential hit, confirm at mip0
        if (coarse_mip > 0u && curr_layer_depth >= (1.0f - h_mip)) {
            curr_h = height_cache_sample_bilinear(cache_pyramid, cache_desc, curr_uv, 0u);
            lookups += 1u;
        } else {
            curr_h = h_mip;
        }
        curr_sd = 1.0f - curr_h;
    }

    // Binary refinement: either direct procedural F (hybrid) or mip0 cache (pure)
    float lo_t = prev_layer_depth;
    float hi_t = curr_layer_depth;
    float lo_sd = prev_sd;
    float hi_sd = curr_sd;
    float2 lo_uv = prev_uv;
    float2 hi_uv = curr_uv;
    uint evals = 0u;

    if (steps > 0u && curr_layer_depth >= curr_sd) {
        uint bsteps = params.binary_steps;
        [loop]
        for (uint b = 0u; b < bsteps; ++b) {
            float  mid_t  = 0.5f * (lo_t + hi_t);
            float2 mid_uv = 0.5f * (lo_uv + hi_uv);
            float  mid_h;
            if (direct_refine) {
                mid_h = saturate(field.sample_height(mid_uv));
                evals += 1u;
            } else {
                mid_h = height_cache_sample_bilinear(cache_pyramid, cache_desc, mid_uv, 0u);
                lookups += 1u;
            }
            float mid_sd = 1.0f - mid_h;

            if (mid_t < mid_sd) {
                lo_t  = mid_t;
                lo_sd = mid_sd;
                lo_uv = mid_uv;
            } else {
                hi_t  = mid_t;
                hi_sd = mid_sd;
                hi_uv = mid_uv;
            }
        }
    }

    float after_diff  = hi_sd - hi_t;
    float before_diff = lo_sd - lo_t;
    float denom = before_diff - after_diff;
    float weight = (denom > POM_EPS) ? saturate(before_diff / denom) : 0.5f;

    res.displaced_uv = lerp(lo_uv, hi_uv, weight);
    res.hit_depth    = saturate(lerp(lo_t, hi_t, weight));
    res.hit_height   = saturate(1.0f - res.hit_depth);

    // Optional cached soft self-shadowing (0 direct procedural evals)
    if (compute_shadow && light_ts.z > POM_EPS) {
        float rem_h = 1.0f - res.hit_height - params.shadow_bias;
        if (rem_h > POM_EPS) {
            uint ssteps = pom_adaptive_step_count(
                light_ts.z,
                params.shadow_min_steps,
                params.shadow_max_steps
            );
            float2 lratio = light_ts.xy / max(light_ts.z, POM_EPS);
            float2 sspan  = lratio * (params.height_scale * rem_h);
            float  sfrac  = 1.0f / float(ssteps);
            float2 sduv   = sspan * sfrac;
            float  sdh    = rem_h * sfrac;

            float2 suv = res.displaced_uv;
            float  rh  = res.hit_height + params.shadow_bias;
            float  mocc = 0.0f;
            [loop]
            for (uint s = 1u; s <= ssteps; ++s) {
                suv += sduv;
                rh  += sdh;
                float sh = height_cache_sample_bilinear(cache_pyramid, cache_desc, suv, 0u);
                lookups += 1u;
                if (sh > rh) {
                    float t = float(s) * sfrac;
                    mocc = max(mocc, (sh - rh) * (1.0f - t) * params.shadow_softness);
                }
            }
            res.visibility = saturate(1.0f - mocc);
        }
    } else if (compute_shadow) {
        res.visibility = 0.0f;
    }

    res.field_evals   = evals;
    res.cache_lookups = lookups;
    res.steps_taken   = steps;
    return res;
}

// ============================================================================
// 9. Built-in Analytical Procedural Height Fields (Zero External Textures)
// ============================================================================

/// Trapezoidal / rectangular synthetic groove with known exact depth.
/// Top plateau h = 1.0; groove floor h = 1.0 - groove_depth centered at groove_center.
public struct SyntheticGrooveField : IHeightField {
    public float groove_center; // Default 0.5
    public float groove_half_w; // Half-width of groove bottom (e.g. 0.10)
    public float bevel_w;       // Wall bevel width (e.g. 0.02; 0 = vertical wall)
    public float groove_depth;  // Known depth in (0, 1] (e.g. 0.80)

    public float sample_height(float2 uv) {
        float x = frac(uv.x);
        float dist = abs(x - groove_center);
        if (dist <= groove_half_w) {
            return saturate(1.0f - groove_depth);
        }
        if (bevel_w > POM_EPS && dist < groove_half_w + bevel_w) {
            float t = (dist - groove_half_w) / bevel_w;
            return saturate(lerp(1.0f - groove_depth, 1.0f, t));
        }
        return 1.0f;
    }

    public float sample_height_lod(float2 uv, float lod) {
        // Simple analytical low-pass approximation for mip evaluation
        float b = bevel_w + exp2(max(lod, 0.0f)) * 0.002f;
        float x = frac(uv.x);
        float dist = abs(x - groove_center);
        if (dist <= groove_half_w) {
            return saturate(1.0f - groove_depth);
        }
        if (dist < groove_half_w + b) {
            float t = (dist - groove_half_w) / max(b, POM_EPS);
            return saturate(lerp(1.0f - groove_depth, 1.0f, t));
        }
        return 1.0f;
    }
};

/// Smooth periodic sine wave height field:
/// h(uv) = 0.5 + 0.5 * amplitude * sin(2 * PI * frequency * uv.x)
public struct SyntheticSineField : IHeightField {
    public float frequency; // Cycles per UV unit (e.g. 2.0)
    public float amplitude; // Amplitude in (0, 1] (e.g. 0.90)

    public float sample_height(float2 uv) {
        return saturate(0.5f + 0.5f * amplitude * sin(2.0f * POM_PI * frequency * uv.x));
    }

    public float sample_height_lod(float2 uv, float lod) {
        // Analytical Gaussian attenuation of sine amplitude with mip level
        float atten = exp(-0.25f * lod * lod);
        return saturate(0.5f + 0.5f * amplitude * atten * sin(2.0f * POM_PI * frequency * uv.x));
    }
};

// ============================================================================
// 10. GPU Compute Entry Points (Cross-Platform Metal MSL / SPIR-V / HLSL-DXIL)
// ============================================================================

public struct PomBenchInput {
    public float2 uv;
    public float3 view_ts;
    public float3 light_ts;
    public uint   variant;        // 0=a, 1=b, 2=c, 3=d, 4=e(hybrid), 5=e(pure-cache)
    public uint   field_kind;     // 0=groove, 1=sine
    public float  height_scale;
    public float  grazing_start;
    public float  grazing_end;
};

public struct PomBenchOutput {
    public float2 displaced_uv;
    public float  hit_depth;
    public float  hit_height;
    public float  visibility;
    public float  grazing_weight;
    public uint   field_evals;
    public uint   cache_lookups;
    public uint   steps_taken;
    public uint   _pad;
};

StructuredBuffer<PomBenchInput>   g_inputs;
StructuredBuffer<float>           g_cache_pyramid;
ConstantBuffer<HeightCacheDesc>   g_cache_desc;
RWStructuredBuffer<PomBenchOutput> g_outputs;
RWStructuredBuffer<float>         g_cache_write;

[shader("compute")]
[numthreads(64, 1, 1)]
public void cs_eval_pom_variants(uint3 tid : SV_DispatchThreadID) {
    uint idx = tid.x;
    PomBenchInput inp = g_inputs[idx];

    PomParams p = pom_default_params(inp.height_scale);
    p.grazing_fade_start = inp.grazing_start;
    p.grazing_fade_end   = inp.grazing_end;

    PomResult r;
    if (inp.field_kind == 0u) {
        SyntheticGrooveField f;
        f.groove_center = 0.5f;
        f.groove_half_w = 0.10f;
        f.bevel_w       = 0.02f;
        f.groove_depth  = 0.80f;

        if (inp.variant == 0u)      r = pom_simple(f, inp.uv, inp.view_ts, p);
        else if (inp.variant == 1u) r = pom_adaptive(f, inp.uv, inp.view_ts, p);
        else if (inp.variant == 2u) r = pom_adaptive_binary(f, inp.uv, inp.view_ts, p);
        else if (inp.variant == 3u) r = pom_self_shadow(f, inp.uv, inp.view_ts, inp.light_ts, p);
        else if (inp.variant == 4u) r = pom_hybrid_cached(f, g_cache_pyramid, g_cache_desc, inp.uv, inp.view_ts, inp.light_ts, p, true, true);
        else                        r = pom_hybrid_cached(f, g_cache_pyramid, g_cache_desc, inp.uv, inp.view_ts, inp.light_ts, p, false, true);
    } else {
        SyntheticSineField f;
        f.frequency = 2.0f;
        f.amplitude = 0.90f;

        if (inp.variant == 0u)      r = pom_simple(f, inp.uv, inp.view_ts, p);
        else if (inp.variant == 1u) r = pom_adaptive(f, inp.uv, inp.view_ts, p);
        else if (inp.variant == 2u) r = pom_adaptive_binary(f, inp.uv, inp.view_ts, p);
        else if (inp.variant == 3u) r = pom_self_shadow(f, inp.uv, inp.view_ts, inp.light_ts, p);
        else if (inp.variant == 4u) r = pom_hybrid_cached(f, g_cache_pyramid, g_cache_desc, inp.uv, inp.view_ts, inp.light_ts, p, true, true);
        else                        r = pom_hybrid_cached(f, g_cache_pyramid, g_cache_desc, inp.uv, inp.view_ts, inp.light_ts, p, false, true);
    }

    PomBenchOutput outp;
    outp.displaced_uv   = r.displaced_uv;
    outp.hit_depth      = r.hit_depth;
    outp.hit_height     = r.hit_height;
    outp.visibility     = r.visibility;
    outp.grazing_weight = r.grazing_weight;
    outp.field_evals    = r.field_evals;
    outp.cache_lookups  = r.cache_lookups;
    outp.steps_taken    = r.steps_taken;
    outp._pad           = 0u;
    g_outputs[idx] = outp;
}

/// GPU Compute Kernel: Bake mip 0 of the procedural height cache (zero external textures).
[shader("compute")]
[numthreads(8, 8, 1)]
public void cs_bake_height_cache_mip0(uint3 tid : SV_DispatchThreadID) {
    uint dim = g_cache_desc.base_size;
    if (tid.x >= dim || tid.y >= dim) return;

    float2 uv = g_cache_desc.uv_origin + ((float2(tid.xy) + 0.5f) / float(dim)) * g_cache_desc.uv_extent;
    SyntheticSineField f;
    f.frequency = 2.0f;
    f.amplitude = 0.90f;

    uint offset = g_cache_desc.mip_offsets[0u];
    g_cache_write[offset + tid.y * dim + tid.x] = f.sample_height(uv);
}

/// GPU Compute Kernel: Downsample mip (L-1) -> mip L using conservative max-height
/// (Tevs et al. 2008 Maximum Mipmaps) so empty-space skipping never misses a peak.
[shader("compute")]
[numthreads(8, 8, 1)]
public void cs_downsample_max_mip(uint3 tid : SV_DispatchThreadID) {
    // Downsamples mip 0 -> mip 1 as representative kernel (generalizable via push constant)
    uint src_dim = g_cache_desc.base_size;
    uint dst_dim = max(1u, src_dim >> 1u);
    if (tid.x >= dst_dim || tid.y >= dst_dim) return;

    uint src_off = g_cache_desc.mip_offsets[0u];
    uint dst_off = g_cache_desc.mip_offsets[1u];

    uint sx = tid.x * 2u;
    uint sy = tid.y * 2u;
    float h00 = g_cache_pyramid[src_off + sy * src_dim + sx];
    float h10 = g_cache_pyramid[src_off + sy * src_dim + min(sx + 1u, src_dim - 1u)];
    float h01 = g_cache_pyramid[src_off + min(sy + 1u, src_dim - 1u) * src_dim + sx];
    float h11 = g_cache_pyramid[src_off + min(sy + 1u, src_dim - 1u) * src_dim + min(sx + 1u, src_dim - 1u)];

    g_cache_write[dst_off + tid.y * dst_dim + tid.x] = max(max(h00, h10), max(h01, h11));
}
