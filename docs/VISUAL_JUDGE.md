# Bob Visual Judge (Apple Vision + FastVLM MLX)

Local, deterministic visual quality scorer (`0..10`) and anti-slop gate for `bob` PNG renders on Apple Silicon (macOS 15+/26+).

## Architecture (2 Apple-Native Layers)

1. **Layer 1 — Apple Vision (`tools/visual_judge/apple_aesthetics.swift`)**:
   - Uses native `VNCalculateImageAestheticsScoresRequest` on the Neural Engine (`0 MB` download, ~60–120 ms warm).
   - Auto-compiles once via `swiftc -O` to `~/.cache/bob-visual-judge/apple-aesthetics` (recompiles if the `.swift` file changes).
   - Emits `overall_score` (`-1..1`), `aesthetic_10` (`0..10`), `is_utility`, and `elapsed_ms`.
2. **Layer 2 — Apple FastVLM MLX (`tools/visual_judge/judge.py`)**:
   - Runs `mlx-community/FastVLM-0.5B-bf16` locally on MLX via Q-Align next-token logit probabilities (deterministic, zero JSON-parse drift).
   - Scores 4 axes (`0..10`): `organic_realism`, `anatomy_silhouette`, `material_microdetail`, `lighting_composition`.
   - Evaluates 9 binary slop detectors (`P(Yes) > 0.50` per `FLAG_THRESHOLDS`):
     - **Organic/composition (6)**: `clay_look`, `broccoli_canopy`, `pinecone_feathers`, `stick_limbs`, `floating_parts`, `bad_framing`.
     - **Relief/material slop (3)**:
       - `flat_painted_texture`: flat 2D patterns painted onto smooth cylinders, cones, spheres, or flat cardboard cutouts without genuine 3D overlapping relief.
       - `blobby_displacement`: lumpy, glossy, puffed-up corncob/meatball vertex displacement or crumpled bumpy spheres with dark pinched creases.
       - `procedural_voronoi_slop`: obvious generic Voronoi cells, crumpled aluminum-foil texture, or mottled airbrushed CGI shader-ball blotches.
   - `composite_10 = 0.85 * mean(vlm_axes) + 0.15 * vision.aesthetic_10`.
3. **Deterministic Image Sanity Check (`compute_image_sanity`)**:
   - Zero-dependency luminance variance (`luma_std`) and edge energy (`edge_mean`) check (PIL fast-path in VLM mode; stdlib PNG fallback for small offline PNGs).
   - Deterministically flags degenerate flat/blank frames (`luma_std < 2.0` or `edge_mean < 0.25`) as `flat_painted_texture` without false-positiving on real shaded renders.

## Strict Gate Policy

`PASS` (exit `0`) **only** when all four conditions hold:
- `composite_10 >= 7.5`
- `min_axis >= 6.5`
- `len(slop_flags) == 0`
- `not vision.is_utility`

Otherwise `FAIL` (exit `2`) with actionable `fixes` listed (exit `1` on runtime/input error).

## Setup (Zero Binaries or Weights in Git)

All compiled binaries, Python environments, and HuggingFace weights stay outside the repository under `~/.cache/`:

```sh
# Optional pre-setup (judge.py also auto-bootstraps on first full run)
mkdir -p ~/.cache/bob-visual-judge
uv venv --python /opt/homebrew/bin/python3.14 ~/.cache/bob-visual-judge/venv
uv pip install --python ~/.cache/bob-visual-judge/venv/bin/python mlx-vlm pillow
```

Model weights are cached automatically in `~/.cache/huggingface/` on first Layer 2 invocation (`mlx-community/FastVLM-0.5B-bf16`, ~1.27 GB).

## CLI Usage

```sh
# Full 2-layer evaluation (human-readable report)
python3 tools/visual_judge/judge.py render.png

# With target asset context and strict JSON output
python3 tools/visual_judge/judge.py render.png --prompt "photorealistic oak tree" --json

# Fast offline Layer 1 only (<150 ms, no VLM/network required)
python3 tools/visual_judge/judge.py render.png --vision-only --json

# Offline unit + Vision smoke test (<1s)
python3 bench/test_visual_judge.py
```

## Live Calibration Baseline (M4 Pro, macOS 26.6.2)

Apple Vision alone scores clean studio clay renders highly (`8.50–9.14`), confirming why Layer 2 FastVLM is required to catch organic/material slop:

| Showcase PNG | Vision `10` | `organic` | `anatomy` | `microdetail` | `lighting` | `composite` | Slop Flags Detected | Verdict (Exit) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- |
| `07_onda6_chicken_lifecycle.png` | 8.50 | 4.81 | 4.21 | 6.24 | 6.21 | **5.84** | `clay_look`, `pinecone_feathers` | **FAIL (2)** |
| `06_onda5_art_craft_hero.png` | 8.71 | 4.28 | 4.67 | 6.26 | 5.93 | **5.80** | `broccoli_canopy`, `stick_limbs` | **FAIL (2)** |
| `08_onda7_foliage_aaa.png` | 9.14 | 4.17 | 4.65 | 6.09 | 6.11 | **5.84** | `clay_look`, `broccoli_canopy`, `stick_limbs` | **FAIL (2)** |

### Relief/Material Slop Calibration (M4 Pro, macOS 26.6.2)

Red-green calibration across 4 bad procedural/relief renders vs. our real botanical reference (`threshold = 0.50`, zero path hardcoding):

| Render | Vision `10` | `composite` | `min_axis` | `flat_painted` | `blobby_disp` | `voronoi_slop` | `edge_mean` | Relief Flags Triggered | Verdict (Exit) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- |
| `texgraph/203_showcase.png` (v1 flat painted) | 8.76 | **6.19** | 5.24 | **0.731** | **0.593** | **0.731** | 4.61 | `flat_painted_texture`, `blobby_displacement`, `procedural_voronoi_slop` | **FAIL (2)** |
| `texgraph-v2/203_showcase.png` (v2 blurry relief) | 8.66 | **6.33** | 5.38 | **0.593** | **0.731** | **0.622** | 5.53 | `flat_painted_texture`, `blobby_displacement`, `procedural_voronoi_slop` | **FAIL (2)** |
| `texgraph-v3/closeup_feather_scales.png` (corncob + cardboard) | 9.00 | **6.60** | 5.75 | **0.679** | **0.593** | 0.294 | 9.44 | `flat_painted_texture`, `blobby_displacement` | **FAIL (2)** |
| `texgraph-v3/closeup_comb_rock.png` (meatball + foil rock) | 7.94 | **5.89** | 4.83 | 0.321 | **0.777** | **0.651** | 8.89 | `blobby_displacement`, `procedural_voronoi_slop` | **FAIL (2)** |
| `etapa4-360/closeup_grass_pine.png` (botanical ref) | 7.88 | 6.32 | 5.15 | 0.407 | 0.202 | 0.321 | 13.96 | **none** (0 false positives) | FAIL (axes only) |

> **RuVector HNSW feedback note**: `harness-kit visual-judge feedback --reject ... --domain bob` currently fails in this torch-free MLX environment (`Real visual-judge runner failed: Missing 'target' path in runner request.`, and its SigLIP embedder requires `torch` + `transformers`), so local calibration relies on FastVLM Q-Align + deterministic image sanity until `harness-kit` supports torch-free MLX/ONNX feedback embeddings.
