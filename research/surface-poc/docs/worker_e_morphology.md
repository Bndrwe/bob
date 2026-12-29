# Aethera Procedural Material Surface Research — Worker E: Material Morphology (Granite, Wood, Brick)

## 1. Overview & Contract

Worker E delivers three self-contained, deterministic, metric (meters), zero-texture Slang material morphology modules compiled and verified across Metal (macOS arm64), SPIR-V, D3D12 HLSL, and CPU (`shader-sharedlib`):

- `research/surface-poc/materials/granite.slang` (`module granite`)
- `research/surface-poc/materials/wood.slang` (`module wood`)
- `research/surface-poc/materials/brick.slang` (`module brick`)

All three modules follow a unified 64-byte cross-API (`std430` / Metal / HLSL / C++) output struct layout with zero `float3` alignment ambiguity:

| Field | Type | Units / Range | Meaning |
| --- | --- | --- | --- |
| `height_m` | `float` | meters (`m`) | Metric surface relief relative to nominal plane |
| `roughness` | `float` | `[0.06, 0.95]` | Perceptual GGX microfacet roughness |
| `metallic` | `float` | `0.0` (strict) | Dielectric constant (`0.0` across all 3 materials) |
| `gradient_xyz_mag` | `float4` | `m/m`, `m/m` | `xyz = ∇h(p)` 3D spatial gradient for Surface Gradient Bump Mapping; `w = \|∇h\|` |
| `albedo_linear` | `float4` | `[0.04, 0.82]` | Physical linear RGB reflectance (zero baked lighting, zero fake AO); `a = 1.0` |
| `semantic_masks` | `float4` | `[0.0, 1.0]` | Material-specific semantic phase/feature weights |

### Exported Slang Signatures

```slang
// granite.slang (module granite)
public GraniteParams defaultGraniteParams(uint seed);
public float         evalGraniteHeight(float3 p_m, GraniteParams params);
public GraniteSample evalGranite(float3 p_m, GraniteParams params);
[shader("compute")] public void evalGraniteBatch(uint3 tid, uniform GraniteParams params, StructuredBuffer<float4> inPositions, RWStructuredBuffer<GraniteSample> outSamples);

// wood.slang (module wood)
public WoodParams defaultWoodParams(uint seed);
public float      evalWoodHeight(float3 p_m, WoodParams params);
public WoodSample evalWood(float3 p_m, WoodParams params);
[shader("compute")] public void evalWoodBatch(uint3 tid, uniform WoodParams params, StructuredBuffer<float4> inPositions, RWStructuredBuffer<WoodSample> outSamples);

// brick.slang (module brick)
public BrickParams defaultBrickParams(uint seed);
public float       evalBrickHeight(float3 p_m, BrickParams params);
public BrickSample evalBrick(float3 p_m, BrickParams params);
[shader("compute")] public void evalBrickBatch(uint3 tid, uniform BrickParams params, StructuredBuffer<float4> inPositions, RWStructuredBuffer<BrickSample> outSamples);
```

---

## 2. Parameter Tables & Physical Calibration

### 2.1 Granite (`materials/granite.slang`)

Plutonic igneous rock modeled as an interlocking 3D Worley crystal mosaic with 3 independent mineral phases, sparse cleavage fractures, weathered pull-out cavities, and a continuous `polish` control.

| Parameter | Type | Default | Range | Physical Role |
| --- | --- | --- | --- | --- |
| `seed` | `uint` | user | `0..2^32-1` | Deterministic PCG3D realization seed |
| `grain_scale_m` | `float` | `0.0060` | `0.001..0.025` m | Nominal interlocking crystal diameter (6 mm) |
| `fracture_scale_m` | `float` | `0.1600` | `0.04..0.50` m | Macro cleavage fracture cell spacing (16 cm) |
| `fracture_strength` | `float` | `0.55` | `[0, 1]` | Macro fracture & cavity depth/density |
| `polish` | `float` | `0.0` | `[0, 1]` | `0` = rough cleft granite; `1` = honed/polished slab |
| `warmth` | `float` | `0.45` | `[0, 1]` | Cool-gray plagioclase vs warm rose-orthoclase feldspar |
| `grad_eps_m` | `float` | `0.00035` | `>= 1e-5` m | Central-difference step for `∇h` |

- **Semantic masks (`semantic_masks`)**: `x = quartz (~32%)`, `y = feldspar (~51%)`, `z = biotite (~17%)`, `w = fracture_cavity`.
- **Calibration**:
  - Quartz (Mohs 7) stands slightly proud (`+0.30..+0.75 mm`), smoky-gray linear albedo `0.42–0.56`, unpolished roughness `0.38–0.50` (polished `0.075`).
  - Feldspar (Mohs 6) shows planar cleavage facets (`0.0..+0.30 mm`), warm cream/pink linear albedo `0.32–0.50`, unpolished roughness `0.54–0.68` (polished `0.115`).
  - Biotite (Mohs 2.5–3) recesses (`-0.48..-0.12 mm`), dark mica linear albedo `0.058–0.105` (strictly `>= 0.04`), unpolished roughness `0.32–0.44` (polished `0.175`).
  - Polishing flattens crystal relief by `92%` (`lerp(1.0, 0.08, polish)`) and lowers face roughness while keeping recessed cleavage pits rough (`~0.86`) since polishing pads cannot reach cavity floors.

### 2.2 Wood (`materials/wood.slang`)

Anisotropic sawn vascular timber with grain aligned along local `+X` and radial growth rings in `YZ`.

| Parameter | Type | Default | Range | Physical Role |
| --- | --- | --- | --- | --- |
| `seed` | `uint` | user | `0..2^32-1` | Deterministic PCG3D realization seed |
| `ring_width_m` | `float` | `0.0065` | `0.002..0.020` m | Nominal annual growth ring width (6.5 mm) |
| `pore_strength` | `float` | `0.55` | `[0, 1]` | Longitudinal vessel pore groove depth/visibility |
| `knot_strength` | `float` | `0.25` | `[0, 1]` | Sparse flow-deflecting knots |
| `weathering` | `float` | `0.15` | `[0, 1]` | Raised grain, silvering desaturation, drying checks |
| `timber_tone` | `float` | `0.45` | `[0, 1]` | `0` = pale ash/oak; `0.5` = warm oak; `1` = dark walnut |
| `grad_eps_m` | `float` | `0.00030` | `>= 1e-5` m | Central-difference step for `∇h` |

- **Semantic masks (`semantic_masks`)**: `x = earlywood`, `y = latewood`, `z = pore_groove`, `w = knot_weathering`.
- **Anti-Artifact Calibration (ZERO Random Black Dots)**:
  - Vessel pores are modeled as smooth, band-limited longitudinal channels stretched `~18:1` along `+X` and concentrated in earlywood (`smoothstep(0.14, 0.44, pore_raw)`).
  - Pore albedo is modulated smoothly to `0.76x` warm heartwood (never thresholded isotropic noise, never black dots, strictly `>= 0.08` linear luminance).
  - Fibers are band-limited to 2 coherent anisotropic octaves (`20:1` stretch), producing strong cross-grain vs along-grain gradient anisotropy (`gy/gx = 46.99x`) with zero high-frequency static.

### 2.3 Brick (`materials/brick.slang`)

Metric ISO/UK fired-clay running-bond masonry using exact 2D rounded-box SDF boundaries.

| Parameter | Type | Default | Range | Physical Role |
| --- | --- | --- | --- | --- |
| `seed` | `uint` | user | `0..2^32-1` | Deterministic PCG3D realization seed |
| `brick_length_m` | `float` | `0.2150` | `>= 0.05` m | Standard metric brick length (215 mm) |
| `brick_height_m` | `float` | `0.0650` | `>= 0.02` m | Standard metric brick height (65 mm) |
| `brick_depth_m` | `float` | `0.1025` | `>= 0.04` m | Standard metric brick depth (102.5 mm) |
| `mortar_joint_m` | `float` | `0.0100` | `>= 0.002` m | Standard mortar joint width (10 mm) |
| `mortar_depth_m` | `float` | `0.0110` | `0.008..0.014` m | Deep mortar recess (-8 mm to -14 mm) |
| `edge_chip` | `float` | `0.45` | `[0, 1]` | Subtle beveled edge spalling/chipping |
| `grad_eps_m` | `float` | `0.00040` | `>= 1e-5` m | Central-difference step for `∇h` |

- **Semantic masks (`semantic_masks`)**: `x = brick_body`, `y = mortar_joint`, `z = edge_bevel_chip`, `w = clay_pore`.
- **Calibration**:
  - Coordinating pitch: `225 mm` horizontal (`215 + 10 mm`), `75 mm` vertical (`65 + 10 mm`), `0.5`-brick running-bond stagger (`112.5 mm`) on odd courses.
  - Rounded kiln corners (`4.5 mm` radius), `5.5 mm` curved shoulder bevel, subtle edge chipping exposing lighter inner fired clay.
  - Per-brick deterministic kiln color variation (terracotta, ochre, muted plum-brown), hand-laid tilt (`±1.2 mm` max), and face offset (`±0.8 mm`).
  - Matte mineral roughness strictly clamped to `[0.78, 0.94]` across both fired clay and lime-cement sand mortar.

---

## 3. Verification Results (`test_worker_e_morphology.py`)

Executed via `python3 research/surface-poc/test_worker_e_morphology.py` (using `slangc 2026.24.2` on macOS arm64, evaluating 4,096 metric samples over `0.60 m × 0.60 m` directly on the compiled Slang CPU `shader-sharedlib` binaries):

### 3.1 Cross-Target Compilation

| Module | Metal MSL | Apple `metallib` | SPIR-V | D3D12 HLSL | DXIL |
| --- | --- | --- | --- | --- | --- |
| `granite.slang` | PASS (15.5 KB) | PASS (13.4 KB) | PASS (712.1 KB) | PASS (13.6 KB) | SKIP (no `dxcompiler` on macOS) |
| `wood.slang` | PASS (13.5 KB) | PASS (13.3 KB) | PASS (552.2 KB) | PASS (11.7 KB) | SKIP (no `dxcompiler` on macOS) |
| `brick.slang` | PASS (11.9 KB) | PASS (13.6 KB) | PASS (551.9 KB) | PASS (10.0 KB) | SKIP (no `dxcompiler` on macOS) |

### 3.2 Measured Physical & Statistical Signatures

| Metric | Granite (`polish=0` / `0.95`) | Wood | Brick |
| --- | --- | --- | --- |
| Height Range (`mm`) | `[-2.26, +1.09]` (std `0.53` → `0.12`) | `[-0.35, +0.25]` (std `0.14`) | `[-11.86, +1.34]` (mortar `-11.02`, face `+0.03`) |
| Relief Peak-to-Peak (`mm`) | `3.35` | `0.60` | `13.21` |
| Linear Albedo `[min, max]` | `[0.056, 0.565]` | `[0.084, 0.367]` | `[0.062, 0.412]` |
| Roughness Mean / Range | `0.560` → `0.201` (pol) | `0.616` | `0.848` (`[0.791, 0.903]`) |
| Metallic | `0.0` (strict) | `0.0` (strict) | `0.0` (strict) |
| Gradient Anisotropy (`gy/gx`) | `0.99×` (isotropic) | `46.99×` (strongly directional) | `1.73×` (horizontal courses) |
| Warmth (`R/B` albedo ratio) | `1.09` (neutral-warm rock) | `2.12` (warm timber) | `2.08` (fired clay + mortar) |
| Gradient FD Consistency Error | `3.13e-06` | `6.55e-06` | `3.38e-05` |
| Seed Determinism / Diversity | Bit-exact / `diff=0.714` | Bit-exact / `diff=0.217` | Bit-exact / `diff=0.890` |
| Material-Specific Proof | Q/F/B = `0.32/0.51/0.17`, frac `7.3%` | `0` black dots, early/late `0.72/0.28` | Running-bond `225×75mm` verified, `std_r=0.057` |

---

## 4. License Audit

100% compliant with repository license boundary (**MIT / Apache-2.0 / CC0-1.0 / Public Domain**). Zero external textures, zero copyleft/GPL/LGPL/AGPL, zero SMPL/SMPL-X or non-commercial assets.

| Algorithm / Component | Reference / Origin | License | Used In |
| --- | --- | --- | --- |
| `pcg3d` 3D integer hash | Jarzynski & Olano, *Hash Functions for GPU Rendering* (JCGT 2020) | MIT / CC0-1.0 compatible | `granite.slang`, `wood.slang`, `brick.slang` |
| 3D Quintic Gradient Noise (`gradNoise3D`) | Ken Perlin, *Improving Noise* (SIGGRAPH 2002) | Public Domain algorithm | `granite.slang`, `wood.slang`, `brick.slang` |
| 3D Cellular Noise (`voronoi3D`) | Steven Worley, *A Cellular Texture Basis Function* (SIGGRAPH 1996) | Public Domain algorithm | `granite.slang` |
| 2D Rounded Box SDF (`sdRoundedBox2D`) | Inigo Quilez, *2D Distance Functions* | MIT License | `brick.slang` |
| Material Morphology Composition & Physical Calibration | Original Worker E implementation | MIT / Apache-2.0 | All 3 modules & test suite |
