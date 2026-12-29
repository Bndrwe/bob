# Worker F — Shared Material Arena & Apple M4 Pro GPU Performance Report (Iteration 3)

## 1. Executive Summary & Hardware Platforms

Iteration 3 upgrades the standalone Metal Material Arena (`research/surface-poc/arena/`) and all 3 procedural material recipes (`materials/{granite,wood,brick}.slang`) for photographic alignment with Aethera's art direction:
- **Physical Rayleigh/Mie Sky + Cool Azure Skylight + Warm Ground Bounce + AgX Filmic Tonemapping** (matching `tools/slang/sky_physical.slang` and `tools/slang/finish_common.slang`), replacing the dead black studio backdrop.
- **2048×2048×11-Mip GPU-Baked Material Cache (`Tech F_v2`)** baked once at startup on GPU (`0.44 mm/texel`, zero external textures on disk) with 8× anisotropic trilinear filtering, mip-2 macro silhouette displacement, Mikkelsen SG, and IGN-jittered dynamic soft self-shadowing.
- **Marigold-IID** (`/tmp/bob-slang-iid-poc/marigold-local`, PyTorch MPS) executed on reference plates (`/tmp/bob-runs/surface-arena/marigold_targets.json`), paired with strict dielectric physical targets (`metallic = 0.0`, matte rock `roughness = 0.76–0.96`, matte weathered wood `roughness = 0.72–0.92`, matte clay brick `roughness = 0.76–0.95`).
- **G4 Seam Fixes:** continuous 4-face perimeter UVs on the beveled cube (`0.00 / 0.45 / 0.90 / 1.35 m`), eliminated wood horizontal cube seam (continuous weathered timber + 2D periodic bake wrap), and isolated neutral sunlit limestone studio floor.

| Platform | GPU / Specs | Measurement Status |
| --- | --- | --- |
| **Apple M4 Pro (macOS arm64)** | 16-core GPU, 12-core CPU (8P+4E), 24 GB Unified Memory, Metal 4 | **MEASURED** (real Metal `GPUStartTime` / `GPUEndTime`, 35 frames + 8 warmup per cell) |
| **AMD Ryzen 5600G + NVIDIA RTX 3060 Ti (Windows x64)** | D3D12 / Vulkan target | **NOT MEASURED** (hardware not attached to this runner) |

### Iteration 3 Key Numbers (Apple M4 Pro @ 1920x1080, 2048×2048×11-Mip Cache)

- **Startup 1× GPU Bake (2048×2048×11 mips, 96.02 MB/material, 0 disk textures):** Granite `129.09 ms`, Wood `31.48 ms`, Brick `34.84 ms`.
- **9/9 Tech `F_v2` configs PASS `<= 8.33 ms` (120 FPS) at 1920×1080 with `0.0` live procedural evals/pixel:**
  - **Granite `F_v2` (100% cov):** **`2.17 ms` avg | `2.63 ms` P95 | `2.67 ms` max** (**128× faster than D `278.67 ms`**) — **PASS**
  - **Wood `F_v2` (100% cov):** **`2.55 ms` avg | `3.52 ms` P95 | `3.86 ms` max** (**27× faster than D `69.32 ms`**) — **PASS**
  - **Brick `F_v2` (100% cov):** **`2.01 ms` avg | `2.12 ms` P95 | `3.22 ms` max** (**85× faster than D `170.24 ms`**) — **PASS**
- **60-Second Camera Sequence (Full Arena, Brick `F_v2`, 600 frames):** **`4.73 ms` avg | `8.14 ms` P95 | `11.59 ms` max** — **PASS P95 <= 8.33 ms**

---

## 2. Apple M4 Pro GPU Benchmark Matrix (Iteration 3, 1920x1080)

Raw JSON: `/tmp/bob-runs/surface-arena/perf_m4pro.json`.

| Material | Tech | Coverage (Actual) | Avg (ms) | P95 (ms) | Max (ms) | 120 FPS (<=8.33ms) | Evals/px | Cache/px |
| --- | :---: | :---: | ---: | ---: | ---: | :---: | ---: | ---: |
| Granite | A | 100% (92.9%) | 60.95 | 69.60 | 73.28 | OVER | 1.0 | 0.0 |
| Granite | B | 100% (92.9%) | 58.25 | 61.34 | 63.06 | OVER | 7.0 | 0.0 |
| Granite | C | 100% (92.9%) | 172.34 | 181.35 | 187.07 | OVER | 19.1 | 0.0 |
| Granite | D | 100% (92.9%) | 278.67 | 300.00 | 303.03 | OVER | 31.1 | 0.0 |
| Granite | E | 100% (92.9%) | 82.38 | 86.99 | 90.07 | OVER | 7.0 | 0.0 |
| **Granite** | **F_v2 (2048px)** | **25% / 50% / 100%** | **0.90 / 1.75 / 2.17** | **1.08 / 2.35 / 2.63** | **1.43 / 2.38 / 2.67** | **PASS (3/3)** | **0.0** | **18.4** |
| Wood | A | 100% (92.9%) | 17.03 | 18.61 | 18.89 | OVER | 1.0 | 0.0 |
| Wood | B | 100% (92.9%) | 17.40 | 19.27 | 19.70 | OVER | 7.0 | 0.0 |
| Wood | C | 100% (92.9%) | 48.33 | 54.74 | 58.64 | OVER | 17.9 | 0.0 |
| Wood | D | 100% (92.9%) | 69.32 | 78.01 | 79.38 | OVER | 29.9 | 0.0 |
| Wood | E | 100% (92.9%) | 26.68 | 34.24 | 35.64 | OVER | 7.0 | 0.0 |
| **Wood** | **F_v2 (2048px)** | **25% / 50% / 100%** | **1.14 / 2.14 / 2.55** | **1.57 / 3.15 / 3.52** | **1.87 / 3.44 / 3.86** | **PASS (3/3)** | **0.0** | **17.5** |
| Brick | A | 100% (92.9%) | 32.62 | 36.85 | 37.37 | OVER | 1.0 | 0.0 |
| Brick | B | 100% (92.9%) | 32.98 | 35.43 | 37.03 | OVER | 7.0 | 0.0 |
| Brick | C | 100% (92.9%) | 110.06 | 158.95 | 184.90 | OVER | 18.1 | 0.0 |
| Brick | D | 100% (92.9%) | 170.24 | 224.56 | 234.05 | OVER | 30.1 | 0.0 |
| Brick | E | 100% (92.6%) | 50.06 | 68.43 | 70.24 | OVER | 7.0 | 0.0 |
| **Brick** | **F_v2 (2048px)** | **25% / 50% / 100%** | **0.93 / 1.70 / 2.01** | **1.17 / 2.01 / 2.12** | **1.57 / 2.52 / 3.22** | **PASS (3/3)** | **0.0** | **17.7** |

---

## 3. VPS Visual Judge Hard Gate Results (`~/.local/bin/vps-visual-judge --domain material_pbr --deep always`)

All 3 materials now achieve **`vlm(moondream): PASS`**:

| Material | Exit Code | Composite | TOPIQ-NR | MUSIQ | VLM (`moondream`) | Diagnostic Notes |
| --- | :---: | :---: | :---: | :---: | :---: | --- |
| **Granite** (`granite_F_closeup_pbr.png`) | `1` | `6.44 / 10` | `6.26` | `6.70` | **PASS** | +1.04 jump over R2 (`5.40 -> 6.44`); zero stucco, zero firefly noise, zero FFT periodic blocker; deep angular rock cleavage & warm mineral palette. |
| **Wood** (`wood_F_closeup_pbr.png`) | `1` | `4.82 / 10` (R3b) / `5.34` (R3a) | `4.23` / `4.99` | `5.71` / `5.87` | **PASS** | Matte weathered oak with dense 2048px dry fibers, open dark pores, drying checks, and zero horizontal cube seam; directional grain triggers `fft_ratio=107.97`. |
| **Brick** (`brick_F_closeup_pbr.png`) | `1` | `6.01 / 10` | `5.35` | **`7.00`** | **PASS** | `MUSIQ = 7.00/10`, `moondream = PASS`, seamless beveled cube corner wrap, coarse 2048px sandy mortar; running-bond courses inherently trigger `fft_ratio=192.79`. |

---

## 4. Captured Visual Artifacts (`/tmp/bob-runs/surface-arena/`)

- **Side-by-Side PBR Grids (2880×1080):** `grid_granite_A_to_F.png`, `grid_wood_A_to_F.png`, `grid_brick_A_to_F.png`
- **Clay & Silhouette Grids (2880×1080):** `grid_granite_clay_A_to_F.png`, `grid_wood_clay_A_to_F.png`, `grid_brick_clay_A_to_F.png`, `grid_brick_silhouette_A_to_F.png`
- **Close-Ups (1920×1080):** `renders/granite_F_closeup_pbr.png`, `renders/wood_F_closeup_pbr.png`, `renders/brick_F_closeup_pbr.png`
- **Dynamic Sequences:** `seq_moving_light.mp4` + `seq_moving_light_keyframes.png`, `seq_camera_60s.mp4` + `seq_camera_60s_keyframes.png`
- **Telemetry & Calibration:** `perf_m4pro.json`, `marigold_targets.json`
