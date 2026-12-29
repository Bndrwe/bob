# R02 (400×400 m) Lightweight Procedural Texturing Strategy — Bob → Aethera Engine

Practical, VRAM-bounded texturing architecture for the **R02 alpine valley map** (`400 × 400 m`, partitioned into `4 × 4` streaming chunks of `100 × 100 m`), integrating the 5 procedural PBR+POM materials authored in [`stdlib/materials/r02_terrain_pbr.pipe`](../stdlib/materials/r02_terrain_pbr.pipe) directly into the Aethera Engine.

---

## 1. Macro 3D vs. Micro POM + Normal + Self-Shadow Boundary

Keeping silhouette fidelity high while staying within a tight mobile/desktop frame budget requires a strict separation between physical geometry and shader relief:

| Layer | Responsibility | R02 Examples | Representation & Budget |
| --- | --- | --- | --- |
| **Macro 3D (Silhouette & Collision)** | Silhouettes, overhangs, line-of-sight cover, wheel-rut depressions, crater rim walls | Cleaved stratified granite outcrops, stepped dry crater rim & talus boulders, jagged alpine crags, instanced olive-straw grass tufts | Chunk heightfield (`129×129` verts / 100 m chunk, `0.78 m` grid) + `EXT_mesh_gpu_instancing` rock/talus/tuft kits (`<= 25k` visible tris/chunk) |
| **Meso 3D (Instanced Scatter)** | Grounding transitions between terrain and cliffs/road edges | Roadside angular pebbles, crater scree cobbles, meadow tussock clusters | GPU-instanced LOD0/LOD1 meshes (`0 KB` extra textures; reuses the 5 terrain materials) |
| **Micro Surface (POM + Normal + Self-Shadow)** | Fine strata steps, orthogonal hairline rock joints, mineral grit, tire-drag striations, cavity snow grain, dry thatch micro-relief | All 5 `r02_*` PBR materials baked at `512 px` (or `1024 px` hero tier) | Tangential normal map (BC5) + packed `AORH` (AO, Roughness, Height) with 6–8 step Parallax Occlusion Mapping + 4-step raking self-shadow in Slang (`pom = 0.006–0.018` UV) |

**Rule of thumb**: Anything projecting `> 8 cm` from the local tangent plane (granite ledges, crater rim steps, boulders, grass blades) MUST be Macro/Meso 3D geometry. Never push `pom > 0.02` on wide terrain tiles — excessive POM on macro terrain causes silhouette swimming and grazing-angle spikes.

---

## 2. Lightweight Splatmap + Conditional Triplanar + Anti-Tiling (Slang)

### 2.1 Four-Channel Deterministic Splat Weights (1 Control Texture / Chunk)
Each `100 × 100 m` chunk stores a single `256 × 256` `RGBA8` splatmap (`64 KB` uncompressed, `1.0 MB` across all 16 chunks), computed offline from the chunk heightfield + road spline:

- **`R` (`r02_dirt_road`)**: Signed distance to the winding road centerline spline (`width = 4.2 m`). UV across road width (`u = 0..1`) aligns the 2 recessed wheel ruts (`|2u - 1| ≈ 0.50`) and raised grassy crown (`|2u - 1| < 0.24`) automatically along the spline tangent `v`.
- **`G` (`r02_stratified_granite` / `r02_dry_crater`)**: Slope + crater-basin mask (`smoothstep(24°, 42°, slope)` for valley outcrops; radial crater-zone flag swaps to `r02_dry_crater` inside the SE impact basin).
- **`B` (`r02_alpine_snow_rock`)**: Altitude + steep-slope mask (`altitude > 48 m` and `slope > 28°` on the northern alpine massif). Snow accumulation inside the material is strictly **cavity-driven** (never a uniform height blanket).
- **`A` (Cavity / Macro-Breakup)**: Precomputed multi-scale ambient curvature (`0 = deep crevice/rut`, `1 = exposed ridge`) used both to sharpen height-blended transitions (`heightLerp`) and to gate crevice moss/snow accumulation.
- **Implicit base weight**: `w_meadow = saturate(1 - (R + G + B))` drives `r02_olive_meadow`.

### 2.2 Conditional Triplanar (Zero Waste on Flat Ground)
- Flat/rolling terrain (`abs(N.z) >= 0.72`, i.e., `< 44°` slope — ~75% of the R02 map) uses **single-plane top-down world UV** (`1×` texture tap).
- Steep granite outcrops, crater walls, and alpine crags (`abs(N.z) < 0.72`) branch dynamically in the Slang fragment shader to **2-axis or 3-axis triplanar** (or UV-unwrapped instanced rock meshes), preventing vertical cliff stretching without paying `3×` bandwidth on the valley floor.

### 2.3 Zero-Tiling Over 400 × 400 m (Two Slang Modes)
1. **Default / Mobile-Fast — Dual-Scale UV + Macro-Variation**:
   - Sample each material at primary scale (`1 tile = 4 m`) plus a single shared `256 × 256` grayscale macro-variation noise texture at `1 tile = 64 m` (`+1` cheap L1-cached tap) modulating albedo value (`±12%`) and roughness (`±0.05`).
   - Completely breaks periodic repetition on `r02_olive_meadow` and `r02_stratified_granite` across the 400 m vista.
2. **High-Quality Desktop — Stochastic Hex-Tiling (Deliot & Heitz)**:
   - On flat meadow and rock strata (`w_meadow` / `w_granite` > 0.05), blend 3 offset-rotated hex-grid samples using precomputed mip derivatives (`ddx`/`ddy`) in Slang. Eliminates all grid periodicity at the cost of `2×` extra taps only on dominant layers (skipped on `r02_dirt_road`, which uses spline-aligned UV).

---

## 3. Exact VRAM & Disk Budget (512 px / 1024 px Packed ORM + BC7/BC5/KTX2)

Each of the 5 R02 materials packs its 5 baked channels (`albedo`, `normal`, `height`, `roughness`, `ao`) into **3 GPU textures** (zero separate metallic map since all 5 terrain materials are dielectric `metallic = 0`):

1. **`_albedo`** (`BC7_SRGB`, 8 bpp): RGB albedo (AO kept separate in `_aorh` for accurate indirect/specular occlusion in Aethera).
2. **`_normal`** (`BC5_UNORM`, 8 bpp): Tangent-space RG normal (`Z = sqrt(1 - x² - y²)` reconstructed in shader; 2× precision vs BC7 normal).
3. **`_aorh`** (`BC7_UNORM` or `ASTC_4x4`, 8 bpp): Packed **`R = AO`**, **`G = Roughness`**, **`B = Height (for POM)`**, **`A = 1.0` (or Cavity mask)**.

### Memory Math (with full mipchain `× 1.333`)

| Tier | Resolution | Per Texture (Mipmapped) | Per Material (3 Maps) | All 5 R02 Materials (VRAM) | Disk (KTX2 + Zstd, est.) |
| --- | --- | ---: | ---: | ---: | ---: |
| **Compact / Mobile** | `512 × 512` | `341 KB` (`BC7`/`BC5`) | `1.00 MB` | **5.00 MB** | **~1.4–1.9 MB** |
| **Hybrid AAA (Recommended)** | `1024 px` Hero (Road, Granite, Alpine) + `512 px` (Meadow, Crater) | `1.33 MB` / `341 KB` | `4.00 MB` / `1.00 MB` | **14.00 MB** | **~4.2–5.5 MB** |
| **Full Ultra** | `1024 × 1024` | `1.33 MB` (`BC7`/`BC5`) | `4.00 MB` | **20.00 MB** | **~6.0–7.8 MB** |
| **Chunk Splatmaps (16×)** | `256 × 256` `RGBA8` (`×16` chunks) | `64 KB` / chunk | — | **1.00 MB** (active 9 chunks: `0.56 MB`) | **~0.35 MB** |

> **Total R02 Terrain Texture Footprint (Hybrid AAA)**: **`15.0 MB` VRAM** (including all 16 chunk splatmaps) and **`~4.6 MB` on disk** — less than a single uncompressed 4K megatexture!

### Shared Slang Shader Architecture (Bob ↔ Aethera)
Because Bob's Metal backend already compiles canonical **Slang** shaders to MSL + SPIR-V (`tools/metal/*.slang`), Bob and Aethera can share the exact same Slang material evaluation module (`r02_terrain_pbr.slang`):
- `eval_pom_height(tex_aorh, uv, view_ts, pom_depth, steps)` — identical POM UV offset + 4-step raking self-shadow in Bob preview renders and Aethera runtime.
- `blend_height_splat(w0..w3, h0..h3, contrast)` — deterministic height-modulated splat transitions.
- `sample_hex_tiled(...)` — optional stochastic hex-tiling for wide valley views.
- Single Slang source compiles via `slangc` to **MSL** (macOS/iOS Metal), **SPIR-V** (Vulkan), and **DXIL** (Windows DX12), guaranteeing 1:1 visual parity between Bob asset authoring and Aethera runtime.

---

## 4. Direct Integration Table — 5 Bob Materials → Aethera Engine

All 5 materials live in `stdlib/materials/r02_terrain_pbr.pipe`, powered by `pbr_graph()` v2 spatial 2D multi-buffer operators (`slope_blur`, `flood_fill` + `ff_rand`/`ff_grad`, `splatter`, `height_blend`, `curvature`/`cavity` — `+32.08 KB` in `target/bob-metal`, 0 ABI change, 100% v1 backwards-compatible), and export 25 lossless 512 px PNG maps (`1.46 MB` total) ready for `toktx --t2 --encode uastc --zcmp 18` into KTX2.

| # | Material Macro | Default Seed | Roughness Range | POM / Bump | Visual Calibration (vs. R02 AAA Plates) | Aethera Splat Channel & Placement |
| --- | --- | ---: | --- | --- | --- | --- |
| 1 | `r02_dirt_road` | `201` | `0.87 – 0.96` | `0.008 / 0.62` | Warm beige-ochre compacted dry dirt/gravel, 2 recessed wheel ruts along `V`, angular pebbles via `splatter(shape=0)`, olive/dry crown tufts via `splatter(shape=1)` + `height_blend` (zero mud/gloss) | Channel `R` (Road Spline SDF, spline-aligned UV, no hex-tiling) |
| 2 | `r02_olive_meadow` | `202` | `0.80 – 0.95` | `0.004 / 0.48` | Desaturated olive alpine meadow built from dense layered `splatter(shape=1)` grass/straw blades + `height_blend` over gritty soil, strong dry straw & soil macro-breakup | Implicit Base (`1 - R - G - B`), dual-scale/hex-tiled + instanced 3D `grass_patch` tufts |
| 3 | `r02_stratified_granite` | `203` | `0.84 – 0.96` | `0.018 / 0.82` | Matte warm-grey mineral granite with `flood_fill(ff_grad + ff_rand)` tilted plates, `slope_blur(min)` geological chipping, `curvature` edge highlights, and dry olive moss strictly inside crevices via `cavity` + `height_blend` | Channel `G` (Valley slope `> 24°` + instanced cleaved outcrop meshes) |
| 4 | `r02_dry_crater` | `204` | `0.87 – 0.96` | `0.015 / 0.74` | Dry stratified warm grey-beige crater walls eroded via `slope_blur(min)`, angular talus splinters via `splatter(shape=2)`, and fine beige dust in depressions via `cavity` + `height_blend` (zero water/gloss) | Channel `G` inside SE crater zone + instanced rim ledges & talus |
| 5 | `r02_alpine_snow_rock` | `205` | `0.82 – 0.96` | `0.014 / 0.74` | Matte dark cool graphite/slate alpine rock with `slope_blur(min)` + `flood_fill(ff_grad)` cleavage facets and granular white/pale-blue snow restricted exclusively to deep crevices via `cavity` + `height_blend` | Channel `B` (High-altitude N massif `> 48 m` + instanced alpine crags) |

### Bob → Aethera Export Pipeline (Zero Manual Authoring)
```sh
# 1. Bake 512px PNG maps (albedo, normal, height, roughness, ao) from Bob stdlib
python3 /tmp/bob-runs/r02-materials/export_pbr_maps.py .

# 2. Pack AORH (R=ao, G=roughness, B=height) and compress to KTX2 (BC7/BC5 via BasisU/UASTC)
#    for m in r02_dirt_road r02_olive_meadow r02_stratified_granite r02_dry_crater r02_alpine_snow_rock:
#      toktx --t2 --encode uastc --genmipmap --zcmp 18 --assign_oetf srgb   ${m}_albedo.ktx2 ${m}/albedo.png
#      toktx --t2 --encode uastc --genmipmap --zcmp 18 --normal_mode        ${m}_normal.ktx2 ${m}/normal.png
#      toktx --t2 --encode uastc --genmipmap --zcmp 18 --assign_oetf linear ${m}_aorh.ktx2   ${m}/aorh.png
```

---

## 5. v2: Shaders Procedurais 3D em Slang (0 PNG, Resolucao Infinita)

Com o Micro-Avanco 3, os **5 biomas oficiais do mapa R02** passam a existir tambem como **shaders procedurais 3D canonicos em Slang** em [`tools/slang/proc_layers.slang`](../tools/slang/proc_layers.slang), eliminando completamente a dependencia de texturas 2D (`0 PNG`, `0 MB` de VRAM de textura para terreno, resolucao infinita em close-up extremo de 20–30 cm e zero seams/tiling em 400 × 400 m).

### 5.1 Os 5 Biomas R02 em Slang (`proc_layers.slang`)

| `proc3d` (Bob `.pipe`) | Enum (`sk`) | Funcao Slang (`proc_layers.slang`) | Caracteristicas 3D (0 PNG) | Roughness |
| --- | ---: | --- | --- | --- |
| `"dirt_road"` | `17` | `eval_proc3d_dirt_road_ex` | Solo seco bege-ocre fosco, 2 sulcos longitudinais compactados, faixa central elevada com relva via `eval_shell_groundcover`, cascalho angular 3D Voronoi nas bordas/centro e transicao organica para o prado | `0.86 – 0.96` |
| `"meadow_turf"` | `16` | `eval_proc3d_meadow_turf_ex` | Solo/cascalho 3D + clumping Voronoi misturando verde-oliva dessaturado, palha seca dourada e solo exposto + raymarched Shell Texturing fino/denso (`~2.5×` densidade, 3–6 cm) com Root AO, Ground Color Blend e Backlit SSS | `0.78 – 0.96` |
| `"granite_moss"` | `15` | `eval_proc3d_granite_moss_ex` | Granito estratificado 3D (quartzo/feldspato/biotita + fraturas Voronoi F2-F1) + musgo seco verde-oliva/amarelado via `eval_shell_groundcover` estritamente limitado por `N.z > 0.62` + cavidade + `height_lerp` (ZERO musgo em parede vertical) | `0.80 – 0.96` |
| `"dry_crater"` | `18` | `eval_proc3d_dry_crater_ex` | Degraus/paredes estratificadas cinza-bege com fraturas ridged + lascas angulares 3D Voronoi + poeira/cascalho bege-claro acumulado nas depressoes/planos via `height_lerp` + `slope` (100% seco, ZERO brilho molhado) | `0.86 – 0.97` |
| `"alpine_snow_rock"` | `19` | `eval_proc3d_alpine_snow_rock_ex` | Rocha ardosia/grafite escura fria 100% fosca com clivagem/cristas afiadas + neve branca/azulada granulosa acumulada EXCLUSIVAMENTE em fendas, calhas e planos superiores (`height_lerp` + cavidade + `slope`; ZERO manchas em parede vertical) | `0.84 – 0.96` |

### 5.2 Como Plugar Direto no Aethera (Vulkan SPIR-V / DX12 DXIL)

Os tres modulos Slang do Bob sao **autocontidos (MIT, zero dependencias externas)** e compilam 1:1 via `slangc` para **Metal MSL** (macOS), **Vulkan SPIR-V** (`-target spirv -profile spirv_1_5`) e **DX12 DXIL** (`-target dxil -profile sm_6_5`):

1. **Materiais 3D (`tools/slang/proc_layers.slang`)**:
   - Importar `import proc_layers;` no fragment/compute shader de terreno do Aethera.
   - Passar posicao local/world-space `p` (`float3`), normal geometrica `N` (`float3`, Z-up), raio de visao `d` (`float3`), `seed`, `scale`, `strength` e pegada de pixel `fp` (`length(fwidth(p))` no rasterizador / cone width no raytracer — ativa anti-aliasing automatico de micro-cristais e shell distance fade).
   - Chamar `Proc3DOut pr = eval_proc3d_layer(kind, p, N, d, seed, scale, strength, fp);` (ou misturar 2 biomas com `height_lerp(h_a, h_b, splat_w, contrast)` usando o splatmap de 4 canais do chunk).
   - Conectar `pr.albedo`, `pr.normal`, `pr.roughness` e `pr.ao` direto no G-Buffer / PBR BRDF do Aethera (`metallic = 0.0`, `dielectric F0 = 0.04`).
2. **Ceu Fisico (`tools/slang/sky_physical.slang`)**:
   - Importar `import sky_physical;` no pass de skybox/IBL do Aethera.
   - Avaliar `eval_physical_sky(dir, sun_dir, sun_intensity)` (Rayleigh + Mie + disco solar + fill frio hemisferico + warm ground bounce) para iluminacao atmosferica 1:1 com os renders de referencia do Bob.
3. **Tonemapping AgX (`tools/slang/finish_common.slang` — `finish_agx`)**:
   - Aplicar `finish_agx(linear_hdr)` no post-process pass do Aethera antes da conversao sRGB/swapchain.
   - Preserva dessaturacao filmica natural em altas luzes (neve alpina, sol rasante, quartzo) sem clip de canal ou contraste plastico.

### 5.3 Compilacao Cross-Platform no Pipeline do Aethera
```sh
# Vulkan (SPIR-V 1.5 — Linux / Windows / Android)
slangc aethera_terrain.slang -I tools/slang -target spirv -profile spirv_1_5 -entry fs_terrain -stage fragment -o terrain.spv

# DirectX 12 (DXIL SM 6.5 — Windows)
slangc aethera_terrain.slang -I tools/slang -target dxil -profile sm_6_5 -entry fs_terrain -stage fragment -o terrain.dxil

# Metal (MSL — macOS / iOS)
slangc aethera_terrain.slang -I tools/slang -target metal -entry fs_terrain -stage fragment -o terrain.metal
```

> **Custo VRAM (v2 Slang puro)**: **`0 MB`** de texturas de terreno (contra `14–20 MB` na v1 baked), mantendo paridade 1:1 CPU/GPU entre Bob e Aethera e permitindo combinar v2 puro em close-up/hero com bake opcional v1 apenas em GPUs mobile low-end.
