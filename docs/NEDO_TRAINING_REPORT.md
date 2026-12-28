# NeDO CC0 Multi-Family Training & Inference Report (Onda 4.1)

## 1. Compliance & License Declaration
- **100% Apache-2.0 / MIT / CC0-1.0**:
  - Bob core runtime & NeDO solver (`src/nedo.rt`): **Apache-2.0 / MIT**, zero external ML runtime dependencies, flat `f32` inference with stack-allocated 8-vertex SIMD batches (`MAX_NEDO_BYTES = 2 MiB`).
  - Synthetic dataset generator (`tools/nedo/dataset_cc0.py`) & multi-family trainer (`tools/nedo/train_cc0.py`): **CC0-1.0** procedural generation only.
  - Fixtures (`bench/fixtures/cc0_mount.obj`, `bench/cases/189_nedo_organic.pipe`): **CC0-1.0**.
- **Zero Forbidden Assets**:
  - **0 SMPL / SMPL-X** body models, weights, meshes, or derived parameters.
  - **0 non-commercial / copyleft (GPL/LGPL/AGPL)** datasets, weights, or dependencies.
  - **0 `.nedo` binary weights committed to Git** (`*.nedo` enforced in `.gitignore`; generated locally into `~/.cache/bob-nedo/`).

## 2. Environment & Architecture
- **Host Hardware**: Apple Silicon **M4 Pro** (macOS arm64, Metal GPU).
- **Training Runtime**: `/opt/homebrew/bin/python3.14` (`mlx 0.31.2` on `Device(gpu, 0)`, `numpy 2.4.3`).
- **Auto-Backend Priority**: `torch (MPS/CPU)` → `mlx (Apple Silicon GPU)` → `numpy (Adam mini-batch)` → `python (stdlib CI fallback)`.
- **Network Architecture** (aligned to `src/nedo.rt`):
  - Input (`16D`): `[rel(3), vnorm(3), clamp(sdf/diag, -1, 1), nc(3), clamp(vel*0.5, -2, 2)(3), lyr, g_norm, stiff]`
  - Backbone: `Linear(16, 188) + SiLU` → `3 × Residual(Linear(188, 188) + SiLU)` → `Linear(188, 3)`
  - Output bound: `|delta_c| <= 0.04 * diag`
  - Parameter count: **110,359** (`H=188, L=3`), serialized as IEEE `f16` (`220,718 B` payload + `32 B` header + CRC32 = **220,750 B** per model).
- **Dataset (`tools/nedo/dataset_cc0.py`)**:
  - **6,000** deterministic synthetic CC0 samples per family (**4,800 train / 1,200 val**, 80/20 split, `seed=42`).
  - Colliders: analytical `sphere`, `cylinder`, `bust/shoulders`, and exact triangle-mesh SDF on `bench/fixtures/cc0_mount.obj`.
  - **Family A (`cloth`)**: cape, tunic, and skirt/mantle across 1, 2, and 3 layers (`lyr ∈ {0, 1, 2}`).
  - **Family B (`softbody`)**: cushion, saddlebag/pouch, and elastic volume under gravity, contact push, and radial Poisson bulge (`lyr = 0`).
  - **Family C (`unified`)**: balanced 50/50 multi-family mixture of cloth and soft-body samples.

## 3. Reproducible Commands
```bash
# 1. Train all 3 full 110,359-param f16 models on Apple M4 Pro MLX GPU (~11.2s total)
/opt/homebrew/bin/python3.14 tools/nedo/train_cc0.py --all-dir ~/.cache/bob-nedo

# Single-family training example (auto-selects torch -> mlx -> numpy -> python)
/opt/homebrew/bin/python3.14 tools/nedo/train_cc0.py --family cloth --out ~/.cache/bob-nedo/nedo_cloth_cc0.nedo

# 2. Build Metal binary (if not already present)
SCCACHE_CACHE_SIZE=4G python3 tools/metal/build.py

# 3. End-to-end NeDO test suite (tests 188 + 189 organic 3-layer + all 3 real .nedo models)
BOB=target/bob-metal python3 bench/test_nedo.py

# 4. Fuzz & geometry contract verification on 189_nedo_organic.pipe
BOB=target/bob-metal python3 bench/fuzz.py check --expect pass bench/cases/189_nedo_organic.pipe

# 5. Real Metal M4 Pro render with nedo_unified_cc0.nedo (isolated temp run)
mkdir -p /tmp/bob-runs/onda-4-1/bench/fixtures
cp bench/fixtures/cc0_mount.obj /tmp/bob-runs/onda-4-1/bench/fixtures/
cp ~/.cache/bob-nedo/nedo_unified_cc0.nedo /tmp/bob-runs/onda-4-1/
sed 's/weights=""/weights="nedo_unified_cc0.nedo"/g' bench/cases/189_nedo_organic.pipe > /tmp/bob-runs/onda-4-1/189_unified.pipe
(cd /tmp/bob-runs/onda-4-1 && "$OLDPWD/target/bob-metal" eval --full --json --visibility --scene --out out.obj --render render.png --spp 32 --size 640x480 189_unified.pipe)
rm -rf /tmp/bob-runs/onda-4-1
```

## 4. Training Metrics (Apple M4 Pro — MLX GPU, `H=188, L=3`, 160 Epochs)
Total wall-clock training time for all 3 models: **11.228 s** (`batch_size=128`, Adam with cosine LR decay `2e-3 -> 6e-5`).

| Model | Params (`f16`) | Bytes | CRC32 | Train MSE (init → final) | Val MSE (init → final) | Val Drop | Raw Pen. Rate | Post Pen. Rate | `min_signed_dist` | Train Time |
| --- | ---: | ---: | --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| `nedo_cloth_cc0.nedo` | 110,359 | 220,750 | `0xdafaa711` | `1.8929e-4 → 4.92e-6` | `1.8699e-4 → 7.54e-6` | **-95.97%** | 3.08% | **0.00%** | `+0.003349` | 4.150 s |
| `nedo_softbody_cc0.nedo` | 110,359 | 220,750 | `0xe3a0e9ed` | `1.4699e-4 → 3.78e-6` | `1.4826e-4 → 4.61e-6` | **-96.89%** | 3.58% | **0.00%** | `+0.003349` | 3.608 s |
| `nedo_unified_cc0.nedo` | 110,359 | 220,750 | `0x02f88fa2` | `1.7116e-4 → 3.37e-6` | `1.6200e-4 → 5.06e-6` | **-96.88%** | 3.17% | **0.00%** | `+0.003349` | 3.447 s |

*Note*: NumPy mini-batch Adam fallback (`--fast --backend numpy`, 120 samples, 16 epochs) also verified on CPU (`0.167 s`, val MSE `1.2333e-4 → 5.109e-5`, `zero_clipping_rate = 1.0`).

## 5. Real `bob-metal` Inference Latency & Anti-Clipping Verification
Measured on Apple M4 Pro (`target/bob-metal`, median of 3 `--full` runs per configuration, `189_nedo_organic.pipe` with 3-layer cloth `mantle` + soft-body `pouch` over `cc0_mount.obj` + bust/cylinder `collider`):

| Scene / Weights | Median `eval_ms` | Budget (`< 25 ms`) | `WT=ok` | Cloth Layers | `min_signed_dist` (`mantle` / `pouch`) | Clipping |
| --- | ---: | --- | --- | ---: | --- | --- |
| `188_nedo_cloth.pipe` (`weights=""`) | **7.13 ms** | PASS | `ok` | 2 | `>= 0.0` | **0** |
| `189_nedo_organic.pipe` (`nedo_cloth_cc0.nedo`) | **10.89 ms** | PASS | `ok` | 3 | `>= 0.0` | **0** |
| `189_nedo_organic.pipe` (`nedo_softbody_cc0.nedo`) | **11.40 ms** | PASS | `ok` | 3 | `>= 0.0` | **0** |
| `189_nedo_organic.pipe` (`nedo_unified_cc0.nedo`) | **12.22 ms** | PASS | `ok` | 3 | `+0.009906 / +0.004000` | **0** |

### Real Metal M4 Pro Path-Traced Render (`189_nedo_organic.pipe` + `nedo_unified_cc0.nedo`)
- Output: `640×480` Metal path-traced PNG (`88,746 B`, `32 spp`, total wall-clock `503.4 ms`).
- Watertightness: `collider=true`, `mantle=true` (3 connected shells, 150 verts, 288 tris), `pouch=true` (42 verts, 80 tris).
- Visibility (without `--scene`): `collider=100,215 px`, `mantle=10,656 px`, `pouch=5,442 px` — all parts clearly visible, **0 clipping**.
