// research/surface-poc/geom_displacement.slang
// Aethera Procedural Material Surface Research — Worker D
// Real-Time Experimental GPU Compute Path:
//   - Metric procedural height field (shared 1:1 with geom_displace_ref.py)
//   - Adaptive screen-space LOD with symmetric integer edge factors (crack-free, skirtless)
//   - LOD geomorphing blend weight to mitigate popping
//   - Conservative AABB expansion ([h_min, h_max]) for frustum/shadow/BLAS bounds
//   - Explicit Collision vs Visual displacement separation contract
//
// Targets: Metal MSL (macOS), Vulkan SPIR-V, HLSL/DXIL (D3D12 Windows)
// License: MIT (original clean-room implementation; zero external textures/deps)

static const uint PROFILE_GROOVE = 0u;
static const uint PROFILE_BRICK  = 1u;
static const uint PROFILE_COBBLE = 2u;
static const float PI            = 3.14159265358979323846f;
static const float TWO_PI        = 6.28318530717958647692f;

// ---------------------------------------------------------------------------
// Data Contracts
// ---------------------------------------------------------------------------

struct HeightFieldParams {
    uint  profileId;       // 0 = groove, 1 = brick, 2 = cobble
    float amplitude;       // Metric peak amplitude in meters (e.g. 0.02 = 2 cm)
    float freqX;           // Spatial frequency along X/U (cycles per meter)
    float freqY;           // Spatial frequency along Y/V (cycles per meter)
    float grooveWidth;     // Groove/mortar half-width in [0.02, 0.45]
    float microScale;      // Subtle micro-relief weight (brick profile: 0.08)
    float collisionMaxAmp; // Max metric delta allowed in physics collision proxy
    float collisionEnable; // 0.0 = rigid base proxy, 1.0 = clamped macro proxy
};

struct CameraLodParams {
    float3 cameraPos;
    float  viewportHeight;
    float  tanHalfFov;
    float  targetPixelsPerEdge; // e.g. 4.0 px for micropolygon-like silhouette
    float  maxTessFactor;       // e.g. 16.0 or 32.0
    float  morphBandRatio;      // e.g. 0.25 (top 25% of integer interval blends)
};

struct AABB {
    float3 bmin;
    float3 bmax;
};

struct BaseVertex {
    float3 position;
    float  _pad0;
    float3 smoothedNormal; // Area/angle-weighted shared normal (identical across seams)
    float  _pad1;
};

struct TriangleIndices {
    uint i0;
    uint i1;
    uint i2;
    uint _pad;
};

struct TriangleLodOutput {
    uint3 edgeTess;       // Symmetric integer edge factors: (e12, e20, e01)
    uint  innerTess;      // Interior tessellation factor
    float3 edgeMorph;     // Geomorphing blend weights in [0, 1] per edge
    float  _pad;
    AABB   conservativeBounds;
};

struct DisplacedVertexOutput {
    float3 visualPos;            // Displaced surface position for G-buffer/shadow
    float  heightMetric;         // Evaluated metric displacement in meters
    float3 analyticalNormal;     // Recomputed surface-gradient normal
    float  maxVisualPenetration; // |visual - collision| bound for contact bias
    float3 collisionPos;         // Collision proxy position (macro-clamped or base)
    float  _pad;
};

// ---------------------------------------------------------------------------
// Shared Metric Procedural Height Field (matches geom_displace_ref.py)
// ---------------------------------------------------------------------------

float smoothstep01(float edge0, float edge1, float x) {
    float denom = max(edge1 - edge0, 1e-6f);
    float t = clamp((x - edge0) / denom, 0.0f, 1.0f);
    return t * t * (3.0f - 2.0f * t);
}

float evalHeightField(float3 p, HeightFieldParams cfg) {
    if (cfg.profileId == PROFILE_GROOVE) {
        // Periodic metric V/U-groove channel along X; continuous in 3D for watertightness
        float phase = frac(p.x * cfg.freqX + 0.5f);
        float distToCenter = abs(phase - 0.5f);
        float groove = 1.0f - smoothstep01(0.0f, cfg.grooveWidth, distToCenter);
        return -cfg.amplitude * groove;
    }

    if (cfg.profileId == PROFILE_BRICK) {
        // Running-bond brick & mortar projected continuously across X+Z and Y
        float u = (p.x + p.z) * cfg.freqX;
        float v = p.y * cfg.freqY;
        float row = floor(v);
        float parity = row - 2.0f * floor(row * 0.5f);
        float uStagger = u + 0.5f * parity;

        float fu = abs(frac(uStagger + 0.5f) - 0.5f);
        float fv = abs(frac(v + 0.5f) - 0.5f);
        float mx = smoothstep01(0.0f, cfg.grooveWidth, fu);
        float my = smoothstep01(0.0f, cfg.grooveWidth, fv);
        float brick = mx * my;
        float micro = cfg.microScale * sin(TWO_PI * (p.x * 3.0f + p.y * 5.0f + p.z * 2.0f));
        return cfg.amplitude * (brick - 0.5f + micro);
    }

    // PROFILE_COBBLE: 3D multi-frequency smooth stone relief
    float a = cos(TWO_PI * cfg.freqX * p.x)
            * cos(TWO_PI * cfg.freqY * p.y)
            * cos(TWO_PI * cfg.freqX * p.z);
    float b = sin(TWO_PI * cfg.freqX * 1.7f * (p.x + p.y - p.z));
    return cfg.amplitude * (0.6f * a + 0.4f * b);
}

// Conservative analytical bounds [h_min, h_max] in meters
float2 getHeightFieldBounds(HeightFieldParams cfg) {
    float amp = abs(cfg.amplitude);
    if (cfg.profileId == PROFILE_GROOVE) {
        return float2(-amp, 0.0f);
    }
    if (cfg.profileId == PROFILE_BRICK) {
        float halfSpan = 0.5f + abs(cfg.microScale);
        return float2(-amp * halfSpan, amp * halfSpan);
    }
    return float2(-amp, amp);
}

// Conservative AABB expansion by [h_min, h_max] for culling & shadow/BLAS safety
AABB expandAABBConservative(AABB baseBox, float2 hBounds) {
    float maxRadius = max(abs(hBounds.x), abs(hBounds.y));
    float3 pad = float3(maxRadius, maxRadius, maxRadius);
    AABB outBox;
    outBox.bmin = baseBox.bmin - pad;
    outBox.bmax = baseBox.bmax + pad;
    return outBox;
}

// Orthonormal tangent basis from smoothed geometric normal (Duff et al. 2017, CC0/MIT)
void buildOrthonormalBasis(float3 n, out float3 t, out float3 b) {
    float s = (n.z >= 0.0f) ? 1.0f : -1.0f;
    float a = -1.0f / (s + n.z);
    float c = n.x * n.y * a;
    t = float3(1.0f + s * n.x * n.x * a, s * c, -s * n.x);
    b = float3(c, s + n.y * n.y * a, -n.y);
}

// Analytical surface-gradient normal recomputation (Mikkelsen 2010 / Blinn 1978)
float3 recomputeAnalyticalNormal(float3 p, float3 nSmooth, HeightFieldParams cfg) {
    float3 n = normalize(nSmooth);
    float3 t, b;
    buildOrthonormalBasis(n, t, b);
    float eps = 1e-4f;
    float dhdt = (evalHeightField(p + t * eps, cfg) - evalHeightField(p - t * eps, cfg)) / (2.0f * eps);
    float dhdb = (evalHeightField(p + b * eps, cfg) - evalHeightField(p - b * eps, cfg)) / (2.0f * eps);
    float3 surfGrad = t * dhdt + b * dhdb;
    return normalize(n - surfGrad);
}

// ---------------------------------------------------------------------------
// Adaptive Screen-Space LOD + Crack-Free Shared-Edge Stitching
// ---------------------------------------------------------------------------

// Strictly symmetric in (p0, p1): f(p0, p1) == f(p1, p0) to bit-level.
// Guarantees adjacent triangles sharing an edge choose identical integer tess factors.
float computeContinuousEdgeLod(float3 p0, float3 p1, CameraLodParams cam) {
    // Canonicalize endpoints so floating-point order is strictly identical
    float3 lo = min(p0, p1);
    float3 hi = max(p0, p1);
    float3 mid = 0.5f * (lo + hi);
    float  edgeLen = length(hi - lo);
    float  dist = max(length(mid - cam.cameraPos), 1e-3f);
    float  projScale = cam.viewportHeight / max(2.0f * cam.tanHalfFov, 1e-4f);
    float  screenPixels = (edgeLen / dist) * projScale;
    float  rawFactor = screenPixels / max(cam.targetPixelsPerEdge, 0.5f);
    return clamp(rawFactor, 1.0f, max(cam.maxTessFactor, 1.0f));
}

uint quantizeCrackFreeEdgeFactor(float contFactor) {
    return max(1u, uint(ceil(contFactor)));
}

// Geomorphing blend factor in [0, 1] inside the upper band of an integer LOD interval
float computeLodMorphWeight(float contFactor, uint intFactor, float morphBandRatio) {
    if (intFactor <= 1u) {
        return 1.0f;
    }
    float band = clamp(morphBandRatio, 0.05f, 0.95f);
    float low = float(intFactor - 1u);
    float fracPart = clamp(contFactor - low, 0.0f, 1.0f);
    return smoothstep01(0.0f, band, fracPart);
}

// Skirtless shared-edge vertex evaluation at quantized step k in [0, edgeTess]
float3 evaluateSharedEdgePoint(
    float3 p0, float3 n0,
    float3 p1, float3 n1,
    uint k, uint edgeTess,
    HeightFieldParams cfg,
    float morphWeight
) {
    float t = float(k) / float(max(edgeTess, 1u));
    float3 baseP = lerp(p0, p1, t);
    float3 baseN = normalize(lerp(n0, n1, t));
    float h = evalHeightField(baseP, cfg);

    // Odd interior vertices smoothly geomorph from parent coarse edge
    bool isOddChild = ((k & 1u) != 0u) && (edgeTess > 1u);
    float hEffective = isOddChild ? (h * morphWeight) : h;
    return baseP + baseN * hEffective;
}

// ---------------------------------------------------------------------------
// Collision vs Visual Displacement Separation Contract
// ---------------------------------------------------------------------------

DisplacedVertexOutput evaluateDisplacementContract(
    BaseVertex v,
    HeightFieldParams cfg
) {
    float3 n = normalize(v.smoothedNormal);
    float  h = evalHeightField(v.position, cfg);
    float3 visualPos = v.position + n * h;

    // Collision proxy either stays on base mesh (micro-relief) or clamps to macro delta
    float hColl = (cfg.collisionEnable > 0.5f)
        ? clamp(h, -cfg.collisionMaxAmp, cfg.collisionMaxAmp)
        : 0.0f;
    float3 collisionPos = v.position + n * hColl;

    DisplacedVertexOutput outV;
    outV.visualPos = visualPos;
    outV.heightMetric = h;
    outV.analyticalNormal = recomputeAnalyticalNormal(v.position, n, cfg);
    outV.maxVisualPenetration = abs(h - hColl);
    outV.collisionPos = collisionPos;
    outV._pad = 0.0f;
    return outV;
}

// ---------------------------------------------------------------------------
// GPU Compute Entrypoints
// ---------------------------------------------------------------------------

cbuffer DisplacementUniforms : register(b0) {
    HeightFieldParams gHeight;
    CameraLodParams   gCamera;
    uint              gVertexCount;
    uint              gTriangleCount;
    uint2             _gPad;
};

StructuredBuffer<BaseVertex>            gBaseVertices    : register(t0);
StructuredBuffer<TriangleIndices>       gTriangles       : register(t1);
RWStructuredBuffer<TriangleLodOutput>   gTriangleLodOut  : register(u0);
RWStructuredBuffer<DisplacedVertexOutput> gDisplacedOut  : register(u1);

[shader("compute")]
[numthreads(64, 1, 1)]
void cs_compute_edge_lod(uint3 tid : SV_DispatchThreadID) {
    uint triIdx = tid.x;
    if (triIdx >= gTriangleCount) {
        return;
    }

    TriangleIndices tri = gTriangles[triIdx];
    float3 p0 = gBaseVertices[tri.i0].position;
    float3 p1 = gBaseVertices[tri.i1].position;
    float3 p2 = gBaseVertices[tri.i2].position;

    // Edge factors opposite to (v0, v1, v2): e0=(p1,p2), e1=(p2,p0), e2=(p0,p1)
    float c0 = computeContinuousEdgeLod(p1, p2, gCamera);
    float c1 = computeContinuousEdgeLod(p2, p0, gCamera);
    float c2 = computeContinuousEdgeLod(p0, p1, gCamera);

    uint t0 = quantizeCrackFreeEdgeFactor(c0);
    uint t1 = quantizeCrackFreeEdgeFactor(c1);
    uint t2 = quantizeCrackFreeEdgeFactor(c2);

    AABB triBox;
    triBox.bmin = min(p0, min(p1, p2));
    triBox.bmax = max(p0, max(p1, p2));
    float2 hBounds = getHeightFieldBounds(gHeight);

    TriangleLodOutput res;
    res.edgeTess = uint3(t0, t1, t2);
    res.innerTess = max(t0, max(t1, t2));
    res.edgeMorph = float3(
        computeLodMorphWeight(c0, t0, gCamera.morphBandRatio),
        computeLodMorphWeight(c1, t1, gCamera.morphBandRatio),
        computeLodMorphWeight(c2, t2, gCamera.morphBandRatio)
    );
    res._pad = 0.0f;
    res.conservativeBounds = expandAABBConservative(triBox, hBounds);

    gTriangleLodOut[triIdx] = res;
}

[shader("compute")]
[numthreads(64, 1, 1)]
void cs_displace_vertices(uint3 tid : SV_DispatchThreadID) {
    uint vIdx = tid.x;
    if (vIdx >= gVertexCount) {
        return;
    }
    BaseVertex v = gBaseVertices[vIdx];
    gDisplacedOut[vIdx] = evaluateDisplacementContract(v, gHeight);
}
