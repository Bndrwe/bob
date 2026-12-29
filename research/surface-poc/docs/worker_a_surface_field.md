# Worker A — Aethera Procedural Material Surface Field Architecture

**Scope**: Canonical reusable `SurfaceField` contract, analytic vs. finite-difference gradient benchmark, 5 synthetic G0 validation fixtures, and algorithm license audit.
**Targets**: C++23 / Slang (`metal` MSL + `metallib` on macOS, `spirv`, `hlsl` SM 6.0 / `dxil` on D3D12 Windows). Zero external textures; zero Blender/MaterialX runtime dependencies.
**Files**:
- [`research/surface-poc/surface_field.slang`](../surface_field.slang)
- [`research/surface-poc/test_worker_a_g0.py`](../test_worker_a_g0.py)

---

## 1. Canonical `SurfaceField` Contract Specification

All procedural surfaces implement `ISurfaceField` in metric units (**meters**) with static Slang dispatch (zero virtual-call overhead across Metal, SPIR-V, and D3D12).

### Exported Constants
- `SF_PI`, `SF_TAU`
- Coordinate spaces: `SF_SPACE_OBJECT = 0u`, `SF_SPACE_WORLD = 1u`
- Gradient modes: `SF_GRAD_ANALYTIC = 0u`, `SF_GRAD_FD_CENTRAL = 1u`, `SF_GRAD_FD_TETRA = 2u`
- G0 fixtures: `SF_FIXTURE_FLAT = 0u`, `SF_FIXTURE_SLOPE = 1u`, `SF_FIXTURE_SINE = 2u`, `SF_FIXTURE_GROOVE = 3u`, `SF_FIXTURE_BRICK = 4u`

### Exported Structs & Interface

| Symbol | Fields / Signatures | Purpose |
| --- | --- | --- |
| `SurfaceBounds` | `float h_min; float h_max;` | Conservative displacement envelope in meters (`h_min <= height_m <= h_max`) for BVH AABB inflation, POM ray-marching, and displacement clamping. |
| `SurfaceBandSpec` | `float macro_freq, meso_freq, micro_freq;` | Band cutoffs in cycles/meter (`m^-1`): Macro (`<= 2 m^-1`), Meso (`2..50 m^-1`), Micro (`> 50 m^-1`). |
| `SurfaceBands` | `float h_macro, h_meso, h_micro; float w_macro, w_meso, w_micro; float filtered_var;` | Per-band heights (m), Nyquist band weights `[0, 1]`, and attenuated sub-pixel gradient variance for Specular AA roughness inflation. |
| `SurfaceMasks` | `float mortar_mask; uint grain_id; float cavity; float edge_wear; float moisture;` | Geometry-driven semantic material masks; `grain_id` is a deterministic 32-bit cell/brick/plank ID. |
| `SurfaceFrame` | `float3 pos_m, normal, tangent, bitangent; float fp_m; uint space, seed;` | Deterministic metric evaluation frame (`T, B, N` via Duff 2017 ONB; no UVs required) + isotropic filter footprint `fp_m` (m) + 32-bit PCG seed. |
| `SurfaceSample` | `float height_m; float3 grad_h; SurfaceBounds bounds; SurfaceBands bands; SurfaceMasks masks;` | Canonical single-call evaluation output. `grad_h = (dh/dx, dh/dy, dh/dz)` in dimensionless `m/m`. |
| `ISurfaceField` | `SurfaceBounds bounds(); float eval_height(SurfaceFrame f); SurfaceSample eval_analytic(SurfaceFrame f);` | Reusable static-dispatch contract consumed by displacement, POM, and surface-gradient normal stages. |
| `G0DispatchParams` | `uint count, _pad0, _pad1, _pad2;` | 16-byte aligned dispatch constant buffer. |
| `G0EvalInput` | `float4 pos_fp; uint4 meta; float4 fd_cfg;` | 48-byte, 16-byte-aligned cross-API POD input (identical layout on Metal, SPIR-V, D3D12, C++23). |
| `G0EvalOutput` | `float4 height_bounds_var, grad_mortar, normal_gid, masks_band;` | 64-byte, 16-byte-aligned cross-API POD output. |

### Exported Helper Functions & Entry Point
- `uint sf_pcg(uint v)` / `float sf_hash31(int3 p, uint seed)` — deterministic 32-bit PCG hash.
- `float sf_quintic(float t)` / `float sf_quintic_deriv(float t)` — C2 quintic smoothstep and exact derivative.
- `float sf_band_weight(float freq_inv_m, float fp_m)` — Nyquist band-limiting weight `smoothstep(0.5*fp, 2.0*fp, 1/freq)`.
- `SurfaceFrame sf_make_frame(float3 pos_m, float3 normal, uint space, uint seed, float fp_m)` — branchless orthonormal frame.
- `float3 sf_surface_gradient(float3 grad_h, float3 N)` / `float3 sf_perturbed_normal(float3 grad_h, float3 N)` — Mikkelsen 2020 surface-gradient normal perturbation.
- `float4 sf_vnoise_3d_signed(float3 p, uint seed)` — C2 quintic 3D value noise in `[-1, 1]` with exact analytical gradient.
- `float3 sf_grad_fd_central<T : ISurfaceField>(T field, SurfaceFrame f, float eps)` — 6-tap central finite difference.
- `float3 sf_grad_fd_tetra<T : ISurfaceField>(T field, SurfaceFrame f, float eps)` — 4-tap tetrahedral finite difference.
- `[shader("compute")] void cs_g0_eval(...)` — G0 validation & benchmark compute kernel (`[numthreads(64, 1, 1)]`).

---

## 2. Analytic Derivatives vs. Finite Differences (Accuracy & GPU Benchmark)

Measured directly on Apple Silicon Metal GPU via `research/surface-poc/test_worker_a_g0.py` (`slangc` 2026.24.2 -> Metal MSL -> `xcrun metallib`, 5 warmup + 20 timed dispatches of `N = 262,144` samples).

### Accuracy Sweep on `SinusoidalWaveField` (`A = 0.02 m`, `k = (2, 1, 0) m^-1`)

| Method | Step `eps` (m) | Max `\|\|grad_err\|\|` (m/m) | Notes |
| --- | --- | --- | --- |
| **Analytic (`eval_analytic`)** | N/A | **`2.41e-7`** | Float32 machine precision; zero tuning parameter. |
| Central FD (6-tap) | `1e-2` | `6.67e-4` | `O(eps^2)` truncation error dominates. |
| Central FD (6-tap) | `1e-3` | **`1.49e-5`** | Optimal float32 balance (still **62x** worse than analytic). |
| Central FD (6-tap) | `1e-4` | `1.03e-4` | Float32 catastrophic cancellation begins. |
| Central FD (6-tap) | `1e-5` | `8.48e-4` | Severe float32 cancellation. |
| Tetrahedral FD (4-tap) | `1e-2` | `1.57e-2` | Diagonal cross-terms increase truncation error. |
| Tetrahedral FD (4-tap) | `1e-3` | `1.58e-3` | Still truncation-dominated. |
| Tetrahedral FD (4-tap) | `1e-4` | **`1.69e-4`** | Optimal for 4-tap (still **700x** worse than analytic). |
| Tetrahedral FD (4-tap) | `1e-5` | `8.55e-4` | Float32 cancellation dominates. |

### GPU Throughput Benchmark (`N = 262,144` samples, Apple Silicon Metal)

| Fixture | Analytic (`eval_analytic`) | Tetrahedral FD (4-tap) | Central FD (6-tap) | Analytic Speedup |
| --- | --- | --- | --- | --- |
| `SinusoidalWaveField` (1-band) | `0.1822 ms` (`1438.7 M/s`) | `0.2524 ms` (`1038.5 M/s`) | `0.1841 ms` (`1424.1 M/s`) | `1.01x` vs Central, `1.39x` vs Tetra (bandwidth-bound) |
| `RoundedBrickField` (SDF + 3D noise) | **`0.1862 ms` (`1408.1 M/s`)** | `0.5537 ms` (`473.5 M/s`) | `0.7387 ms` (`354.9 M/s`) | **`3.97x` vs Central**, **`2.97x` vs Tetra** |

### Architectural Recommendation
1. **Default to Analytic Gradients (`eval_analytic`)** for all native Aethera procedural primitives: keeps multi-band fields memory-bandwidth bound (`~1.41 Gsamples/s`), avoids `eps` tuning, and eliminates float32 cancellation artifacts at micro scales.
2. **Retain `sf_grad_fd_tetra` / `sf_grad_fd_central` as G0 oracles and escape hatches** for black-box/non-differentiable user fields (recommended default `eps = max(1e-4f, 0.25f * fp_m)`).

---

## 3. G0 Validation Results & Cross-API Compilation

### Cross-API `slangc` Compilation Matrix
- **Metal MSL (`-target metal`)**: PASS (`49,487 B`) -> `xcrun metal` + `metallib`: PASS (`24,272 B`, zero warnings).
- **Vulkan SPIR-V (`-target spirv`)**: PASS (`139,244 B`).
- **D3D12 HLSL SM 6.0 (`-target hlsl -profile cs_6_0`)**: PASS (`37,455 B`).
- **D3D12 DXIL (`-target dxil`)**: Host-dependent (`dxc` unavailable on macOS; validated via HLSL SM 6.0 + SPIR-V on macOS, auto-verified when `dxc` is present on Windows).

### Synthetic G0 Fixtures (5/5 PASS on Metal GPU)

| # | Fixture | Samples | Key Verified Metrics | Status |
| --- | --- | --- | --- | --- |
| 1 | `FlatSurfaceField` | 256 | `max_h_err = 0.0`, `max_grad_err = 0.0`, `N' == (0,0,1)`, all masks `0.0` | **PASS** |
| 2 | `LinearSlopeField` | 256 | `max_h_err = 3.81e-8 m`, `max_analytic_grad_err = 5.96e-9`, `max_fd_err = 2.08e-4`, bounds hold | **PASS** |
| 3 | `SinusoidalWaveField` | 256 | `max_h_err = 2.08e-8 m`, `max_analytic_grad_err = 2.41e-7`, `fp` attenuation -> `filtered_var = 0.0395` | **PASS** |
| 4 | `RecessedGrooveField` | 201 | `center_depth = -0.008000 m`, `outer_h = 0.0 m`, `max_bevel_fd_err = 2.03e-3`, `peak_edge_wear = 1.0` | **PASS** |
| 5 | `RoundedBrickField` | 1,600 | `bounds = [-0.0085, +0.0005] m` strictly respected, `12` deterministic `grain_id`s, `p95_analytic_vs_fd_err = 4.96e-4`, `w_micro` band-limited (`filtered_var = 0.0036`) | **PASS** |

---

## 4. Algorithm & Dependency License Audit

All algorithms in `surface_field.slang` and `test_worker_a_g0.py` are clean-room implementations of permissive / public-domain mathematical formulations (**100% MIT / Apache-2.0 / CC0-1.0 compatible**; **0 copyleft**, **0 non-commercial**, **0 SMPL/SMPL-X**, **0 external textures or runtime deps**).

| Component / Algorithm | Source / Reference | License / Status |
| --- | --- | --- |
| `SurfaceField` contract, G0 fixtures, Metal runner | Clean-room implementation for Bob/Aethera | **MIT** |
| `sf_pcg` (PCG32 RXS-M-XS-32) | O'Neill, *PCG: A Family of Simple Fast Space-Efficient Statistically Good Algorithms for Random Number Generation* (2014) | **Apache-2.0 / MIT** |
| `sf_make_frame` (Branchless ONB) | Duff et al., *Building an Orthonormal Basis, Revisited*, JCGT 6(1), 2017 | **Public Domain / CC0-1.0** (Pixar Technical Memo / JCGT math) |
| `sf_quintic`, `sf_vnoise_3d_signed` | Perlin (2002) C2 quintic interpolant + analytical trilinear value-noise derivative | **Public Domain math / MIT** |
| `sf_surface_gradient`, `sf_perturbed_normal` | Mikkelsen, *Surface Gradient–Based Bump Mapping Framework*, JCGT 9(3), 2020 | **Public Domain math / MIT** |
| `sf_grad_fd_tetra` (4-tap tetrahedral FD) | Standard 4-point simplex/tetrahedral stencil (popularized by Inigo Quilez) | **Public Domain math / MIT** |
| `sf_band_weight` & `filtered_var` | Standard Nyquist smoothstep attenuation + Kaplanyan/Tokuyoshi (2019) variance-to-roughness formulation | **Public Domain math / MIT** |
| `RoundedBrickField` 2D rounded-box SDF | Exact Euclidean distance to axis-aligned box with bevel radius | **Public Domain math / MIT** |
