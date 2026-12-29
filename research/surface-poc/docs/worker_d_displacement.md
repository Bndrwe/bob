# Worker D — Geometric Displacement Reference & Real-Time GPU Compute Path

**Scope**: Aethera Procedural Material Surface Research (Green Zone: `research/surface-poc/`)
**Targets**: C++23 / Slang (`Metal MSL` macOS arm64 + `SPIR-V` / `HLSL` / `DXIL` D3D12 Windows x64)
**Constraints**: Zero external textures, zero edits to production `src/` or Aethera, 100% MIT / Apache-2.0 / CC0-1.0.

---

## 1. Dual-Path Architecture (Shared Metric Height Field)

Both displacement paths evaluate the **exact same deterministic, metric procedural 3D height field** (`evalHeightField` / `eval_height_field`) in meters across three built-in profiles (`PROFILE_GROOVE = 0`, `PROFILE_BRICK = 1`, `PROFILE_COBBLE = 2`):

| Path | Artifact | Role |
| --- | --- | --- |
| **(a) High-Resolution Ground-Truth Reference** | `research/surface-poc/geom_displace_ref.py` | Pure Python stdlib watertight Loop-topology subdivider for `plane`, `wall`, `cube`, and `sphere`. Displaces along angle-weighted smoothed geometric normals, computes conservative AABBs `[h_min, h_max]`, and recomputes both geometric and analytical surface-gradient normals. Serves as the quantitative ground-truth silhouette and shadow oracle for evaluating POM/bump/parallax approximations. |
| **(b) Real-Time Experimental GPU Compute Path** | `research/surface-poc/geom_displacement.slang` | Cross-API Slang compute kernels (`cs_compute_edge_lod`, `cs_displace_vertices`) implementing symmetric screen-space integer edge tessellation, skirtless T-junction prevention, LOD geomorphing weights, conservative cluster AABBs, and the collision vs visual separation contract. |

---

## 2. Unreal Nanite Displacement — Architectural Lessons (Reference Only, Zero Dependency)

Unreal Engine 5's Nanite Programmable Rasterizer / Tessellation (Karis et al., SIGGRAPH 2021 & UE 5.3+ Nanite Tessellation) provides key architectural lessons that inform Aethera's clean-room design without any engine dependency:

1. **Displacement Bounds Must Be Conservative & Known Before Rasterization**:
   Nanite expands cluster bounding boxes/spheres by `[MinDisplacement, MaxDisplacement]` prior to hierarchical culling, HZB occlusion, and virtual shadow map (VSM) invalidation. Without conservative AABB expansion, displaced geometry pops out of frustum/shadow tiles at grazing angles.
   - *Aethera adoption*: `getHeightFieldBounds` + `expandAABBConservative` inflate every base triangle/cluster AABB by `max(|h_min|, |h_max|)` in meters before culling, shadow pass, or raytracing BLAS build.
2. **Crack-Free Shared Edges Without Skirts**:
   Classic hardware tessellation cracks whenever adjacent patches disagree on edge tessellation factors or sample discontinuous UV normals at hard seams (e.g., cube corners). Nanite avoids cracks by using **watertight edge-symmetric subdivision decisions** and **shared displacement normals** across seams.
   - *Aethera adoption*:
     - **Shared 3D field**: `evalHeightField(float3 p, ...)` is a continuous 3D scalar field in metric space, so shared vertices evaluate identically without UV seam discontinuities.
     - **Smoothed shared normals**: Angle-weighted smoothed geometric normals (`smoothedNormal`) are stored per shared vertex; hard shading normals remain separate for lighting or are replaced by `recomputeAnalyticalNormal`.
     - **Bit-identical symmetric edge LOD**: `computeContinuousEdgeLod(p0, p1, cam)` canonicalizes endpoints via `lo = min(p0, p1)` and `hi = max(p0, p1)` before computing `mid`, `edgeLen`, and `dist`. Both incident triangles compute the exact same integer factor `T_edge = ceil(contFactor)`.
3. **Screen-Space Pixel-Error Driven Subdivision (Micropolygon Target)**:
   Subdividing uniformly wastes triangles at distance and under-samples close-up silhouettes. Targeting a fixed screen-space edge length (`targetPixelsPerEdge`, e.g., `2–4 px` for real-time compute or `1 px` for hero assets) scales triangle density inversely with camera distance.
4. **Compute-First Pipeline for Metal + D3D12 Portability**:
   Metal lacks D3D12 hull/domain hardware tessellation stages in the same form (Metal uses post-tessellation vertex functions or mesh shaders). Implementing LOD evaluation (`cs_compute_edge_lod`) and vertex displacement (`cs_displace_vertices`) in **Slang compute shaders** ensures identical math and buffer layouts across Metal MSL (macOS arm64), Vulkan SPIR-V, and D3D12 HLSL/DXIL (Windows x64), while remaining compatible with indirect compute-to-mesh-shader or indexed-indirect draw pipelines.

---

## 3. Silhouette & Shadow Consistency (Why Geometric Reference Matters)

Parallax Occlusion Mapping (POM) and tangent-space normal mapping fail in three measurable ways compared to true geometric displacement:
- **Silhouette clipping**: POM cannot extrude beyond the base triangle silhouette; bricks, grooves, and stone bevels flatten to a razor-straight polygon edge at grazing angles (`N·V -> 0`).
- **Shadow terminator & receiver mismatch**: Base-mesh shadow maps cast flat edges that disagree with POM self-shadowing, causing floating contact shadows or light leaks at corners.
- **Analytical normal divergence**: Height-derived normal maps that ignore surface curvature or non-uniform UV stretching diverge from the true displaced geometric normal.

`geom_displace_ref.py` eliminates guesswork by generating the exact watertight displaced mesh + analytical surface-gradient normals (`N_disp = normalize(N_smooth - grad_t(H))`). Workers evaluating POM/self-shadowing can diff their silhouette height profile and shaded normals directly against `DisplacedMesh` using identical `HeightFieldParams`.

---

## 4. Adaptive Screen-Space LOD & Popping Mitigation

When `T_edge` transitions discretely from `k` to `k + 1`, newly inserted vertices can visibly "pop" along the normal. Our compute contract mitigates popping through three mechanisms:

1. **Continuous Geomorphing Band (`computeLodMorphWeight`)**:
   Within the bottom `morphBandRatio` (default `0.25`) of each integer LOD interval `(intFactor - 1, intFactor]`, a `smoothstep01` morph weight `w in [0, 1]` scales the displacement of odd newly-introduced child vertices (`h_eff = h * w`). As the camera approaches, child vertices glide smoothly from the coarse parent edge to their full metric height.
2. **Symmetric Edge Quantization (`quantizeCrackFreeEdgeFactor`)**:
   Because `computeContinuousEdgeLod(p0, p1)` is strictly commutative (`f(p0, p1) == f(p1, p0)`), adjacent triangles share both the exact integer `edgeTess` and the exact `edgeMorph` weight along their common edge — eliminating T-junctions without geometry skirts.
3. **Conservative AABB Stability**:
   Cluster AABBs depend only on the analytical `[h_min, h_max]` bounds, not on the current LOD level, so frustum/shadow culling never flickers during LOD transitions.

---

## 5. Collision vs Visual Displacement Separation Contract

High-frequency visual displacement (e.g., 2 cm brick mortar joints or sharp machined grooves) causes severe physics artifacts if fed directly into collision meshes: character controller capsules snag on mortar seams, rigid bodies jitter on micro-relief, and broadphase BVHs bloat.

`DisplacedVertexOutput` enforces an explicit dual-surface contract:
- **`visualPos = p + n * h`**: Full metric procedural height for G-buffer, visibility buffer, and shadow depth passes.
- **`collisionPos = p + n * h_coll`**:
  - *Micro-relief mode* (`collisionEnable == 0.0`, default for `|h| <= 2–3 cm` surface detail): `h_coll = 0.0`, keeping physics on the clean, watertight base mesh.
  - *Macro-relief mode* (`collisionEnable == 1.0`, for terrain/curbs/deep masonry): `h_coll = clamp(h, -collisionMaxAmp, +collisionMaxAmp)`, bounding physics deviation to low-frequency macro slope.
- **`maxVisualPenetration = |h - h_coll|`**: Exported per vertex so foot-IK, decal projection, and shadow-bias systems know the exact metric gap between visual and physical surfaces.

---

## 6. Exported Signatures & Verified Metrics

### Slang Exports (`research/surface-poc/geom_displacement.slang`)
- **Structs**: `HeightFieldParams`, `CameraLodParams`, `AABB`, `BaseVertex`, `TriangleIndices`, `TriangleLodOutput`, `DisplacedVertexOutput`
- **Functions**: `evalHeightField`, `getHeightFieldBounds`, `expandAABBConservative`, `buildOrthonormalBasis`, `recomputeAnalyticalNormal`, `computeContinuousEdgeLod`, `quantizeCrackFreeEdgeFactor`, `computeLodMorphWeight`, `evaluateSharedEdgePoint`, `evaluateDisplacementContract`
- **Compute Entrypoints**:
  - `cs_compute_edge_lod(uint3 tid : SV_DispatchThreadID)` (`[numthreads(64, 1, 1)]`)
  - `cs_displace_vertices(uint3 tid : SV_DispatchThreadID)` (`[numthreads(64, 1, 1)]`)

### Python Reference Exports (`research/surface-poc/geom_displace_ref.py`)
- **Primitives**: `make_plane`, `make_box`, `make_cube`, `make_wall`, `make_sphere`
- **Core Pipeline**: `subdivide_watertight`, `compute_smoothed_normals`, `eval_height_field`, `height_field_bounds`, `recompute_analytical_normal`, `expand_aabb_conservative`, `verify_watertight`, `displace_mesh_reference`
- **LOD Parity**: `compute_continuous_edge_lod`, `quantize_crack_free_edge_factor`

### Measured Verification Results (`python3 research/surface-poc/test_worker_d_disp.py`)
- **Test suite**: 5/5 tests PASSED (`1.61s`, zero third-party Python dependencies).
- **`slangc` (v2026.24.2) cross-target compilation**:
  - `cs_compute_edge_lod`: Metal MSL `7,198 B` | SPIR-V `9,340 B` | HLSL `5,561 B`
  - `cs_displace_vertices`: Metal MSL `7,118 B` | SPIR-V `17,880 B` | HLSL `5,528 B`
  - *(DXIL compilation is additionally probed when DXC is present on Windows/D3D12 hosts.)*
- **Watertightness**: `0` boundary edges, `0` non-manifold edges, `0` orientation mismatches on `cube` (98 verts, 192 tris; all 8 corners shared), `wall`, and `sphere`; `0` non-manifold edges on `plane`.
- **Conservative AABB**: `100%` of displaced vertices strictly contained in `conservative_aabb` across all primitives and profiles.
- **Silhouette & Normal Fidelity** (`64x64` reference plane):
  - Groove profile span: `0.024000 m` vs `0.024000 m` analytical target (`0.000%` error)
  - Brick profile span: `0.020000 m` vs `0.020000 m` analytical target (`0.000%` error)
  - Analytical vs geometric displaced normal mean cosine: `0.99847`

---

## 7. License Audit

| Component / Algorithm | Source / Reference | License | Compliance |
| --- | --- | --- | --- |
| `geom_displacement.slang` & `geom_displace_ref.py` | Original clean-room implementation (Worker D) | **MIT** | Compliant |
| Branchless Orthonormal Basis (`buildOrthonormalBasis`) | Duff et al., *"Building an Orthonormal Basis, Revisited"*, JCGT 2017 | **CC0-1.0 / Public Domain** | Compliant |
| Surface-Gradient Perturbed Normal (`N - grad_t(H)`) | Blinn (1978) / Mikkelsen (2010), standard differential geometry | **Public Domain / Standard Math** | Compliant |
| Loop-Topology Midpoint 1-to-4 Subdivision | Standard half-edge midpoint refinement | **Public Domain / Standard Math** | Compliant |
| Unreal Nanite Displacement (architectural study) | Karis et al., SIGGRAPH 2021 (conceptual reference only; zero code/SDK copied) | **Reference Only (0 dependency)** | Compliant |
| External textures / SMPL / copyleft assets | None (`0` external files) | **N/A** | Compliant |
