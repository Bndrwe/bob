# Bob Baseline — Apple M4 Pro (arm64 / Metal) & Swarm v3 Harness

- **Date:** 2026-12-27
- **Repo / Branch / Base SHA:** `SouzaRodrigo61/bob` / `SouzaRodrigo61/fase-0-harness-baseline` / `6896039`
- **Host:** macOS `arm64`, Apple M4 Pro (12 CPU threads + Metal ray tracing GPU)
- **Toolchain:** `rustc 1.98.1` (`rust-src` installed), `sccache` (`SCCACHE_CACHE_SIZE=4G`), `xcrun clang`, Python 3

> **Build architecture note:** `bob` is written in **Rattle** (`src/*.rt`, `kernel/src/lib.rt`, `heap/`), not a Cargo crate (there is no root `Cargo.toml`). The native Apple Silicon Metal release binary is built via `python3 tools/metal/build.py` (which uses `tools/metal/compat.py` + `tools/native/build.py` to translate `.rt` into a temporary Rust 2021 crate and link Objective-C/Metal shaders into `target/bob-metal`).

---

## 1. Swarm v3 Harness & Layer 0 Caches

- **Layer 0 (outside Git):**
  - CBM CLI index: `~/.cache/bob-cbm/bob.db` (symlink to CBM store; 260 files indexed, 4,972 nodes, 20,288 edges, `status=ready`) + `~/.cache/bob-cbm/index_status.json`
  - Graphify docs/specs graph: `~/.cache/bob-graphify/GRAPH_REPORT.md` (9 files, 72 nodes, 73 edges, 10 communities)
  - Telemetry log: `~/.cache/bob-harness/events.jsonl`
- **Local hooks (`git config core.hooksPath .githooks`, zero new GitHub Actions):**
  - `.githooks/pre-push`: diff-filtered local gate (<2s; verified at `143ms` on dry-run) checking zero new `.github/workflows/*`, `LICENSE`/artifact hygiene, >5MB binary block, `rustfmt`/`cargo fmt` on `.rs`, AST syntax check on `.py`, and `tools/metal/check.py --fields` on `src/*.rt` or `tools/metal/*.rs`.
  - `.githooks/post-merge`: lightweight Layer 0 index refresh + `/tmp/bob-runs` >24h purge.
- **Guard scripts (`scripts/harness/`):**
  - `guard_scope.py`: validates git diff/untracked files against Green Zone allowlist + forbidden globs.
  - `loop_guard.py`: hashes normalized errors and aborts (`exit 2`) after 2 consecutive repeats.
  - `spec_check.py`: enforces micro-specs `<=15` non-empty lines with explicit `Green Zone` declaration.

---

## 2. Release Build & Binary Baseline (`target/bob-metal`)

| Metric | Measured Value |
| --- | --- |
| Build command | `SCCACHE_CACHE_SIZE=4G RUSTC_WRAPPER=sccache python3 tools/metal/build.py` |
| Cold release build time | `~75s` (1m15s wall, includes `build-std` + Metal ObjC objects + ad-hoc signing) |
| Binary version / arch | `bob-metal 1.3.2` (`Mach-O 64-bit executable arm64`) |
| Exact binary size | `1,244,528` bytes (`1.187 MiB` / `1.245 MB`) |
| Detected devices | `cpu 12 threads`, `metal Apple M4 Pro (ray tracing)` |

---

## 3. Test Suite Baseline (Unmodified Source)

| Suite | Status | Count / Details | Time |
| --- | --- | --- | --- |
| `python3 tools/metal/check.py --fields` | **PASS** | All `Material`/`RLight`/`World`/`Cam`/`Ctx`/`Env` fields accounted for | `0.13s` |
| `python3 tools/metal/test_compat.py` | **PASS** | `3/3` tests OK | `0.18s` |
| `python3 tools/metal/check.py` | **FAIL** *(pre-existing)* | `material_spheres` passes (`MAE 0.5811`, `PSNR 45.77 dB`); fails at `tools/metal/check.py:308` (`incorrect alpha` on CPU vs Metal transparent coverage) | `1.49s` |
| `BOB=target/bob-metal python3 bench/test_remesh.py` | **PASS** | `8/8` OK (`1 skipped`) | `0.34s` |
| `BOB=target/bob-metal python3 bench/test_formats.py` | **PASS** | `11/11` OK (GLB, USDZ, USDA, STL, OBJ, 3MF, STEP, etc.) | `0.32s` |
| `BOB=target/bob-metal python3 bench/test_deform_more.py` | **PASS** | OK | `3.93s` |
| `BOB=target/bob-metal python3 tools/mcp/test_mcp.py` | **PASS** | `0 failed` | `10.33s` |
| `BOB=target/bob-metal python3 bench/fuzz.py check --expect pass bench/cases/*.pipe` | **PASS** | `182/182` handmade degenerate cases passed | `4.73s` |

---

## 4. `.pipe` Execution Benchmarks (Apple M4 Pro)

All runs executed in `/tmp/bob-runs/<run-id>` (auto-cleaned via `trap EXIT`), median of 3 runs (`eval`) or 2 runs (`render`):

| Workload | Median Time | Runs (ms) | Output Size & Validation |
| --- | --- | --- | --- |
| `eval` `examples/teapot.pipe` -> `.glb` | `18.0 ms` | `18.5, 17.4, 18.0` | `255,128 B` (`magic=glTF`) |
| `eval` `examples/teapot.pipe` -> `.obj` | `17.5 ms` | `17.5, 17.7, 17.2` | `542,899 B` (`# bo...`) |
| `eval` `examples/teapot.pipe` -> `.usdz` | `23.1 ms` | `23.1, 23.5, 22.9` | `655,262 B` (`ZIP PK\x03\x04`) |
| `eval` `bench/cases/156_remesh.pipe` -> `.glb` | `10.5 ms` | `10.5, 10.5, 10.6` | `34,056 B` (`magic=glTF`) |
| `eval` `examples/tree.pipe` -> `.glb` | `9.0 ms` | `9.0, 8.9, 9.1` | `7,040 B` (`magic=glTF`) |
| `render --gpu` `examples/material_spheres.pipe` -> `.png` | `340.6 ms` | `333.3, 347.8` | `166,119 B` (`PNG`, **7.3x vs CPU**) |
| `render --cpu` `examples/material_spheres.pipe` -> `.png` | `2495.2 ms` | `1739.1, 3251.2` | `170,762 B` (`PNG`) |

---

## 5. Wave 1 Target Map (Input for Phase A)

> **Critical Rattle constraint (`m!` packed messages):** Any new or edited error/warning string using `m!("...")` (`src/main.rt:73-78`) indexes into `src/packed.rt`. After editing any `m!(...)` string, run `python3 tools/text/pack.py` or compilation will fail.

### a) `.pipe` Parser, AST, and Command Executor
- **Lexer / AST / Parser:** `src/lang.rt`
  - `lex()` (`src/lang.rt:112`), `Expr` (`src/lang.rt:283`), `Stmt` (`src/lang.rt:306`), `parse()` (`src/lang.rt:748`)
- **Interpreter & Dispatch Tables:** `src/lang.rt`
  - `Interp` (`src/lang.rt:1224`)
  - Rig/anim dispatch (`src/lang.rt:2954`)
  - Scene/CSG/statement dispatch (`src/lang.rt:3452`)
  - **Pipe/modifier dispatch** (`remesh`, `deform`, `subsurf`, `fur`, `smooth_add`, etc.): `src/lang.rt:3845` (`which(name, "...")`)
  - 2D sketch dispatch (`src/lang.rt:5377`)
  - **Primitive dispatch** (`box`, `tube`, `sweep`, `loft`, `terrain`, etc.): `src/lang.rt:5561` (`primitive()`)
- **CLI runner:** `src/cli.rt` — `parse_opts()` (`L169`), `eval_at()` (`L459`), `eval_with()` (`L1177`), `eval_loaded()` (`L1633`)
- **Language spec (`bob spec`):** `src/spec.txt` (`L15`, `L138-139`)

### b) `remesh()` and the `1/128` Voxel Cap
- **Cap enforcement:** `src/ops.rt:2917-2924` — `pub fn voxel(size: Real, long: Real, warn: &mut Vec<String>) -> Real`:
  - `let least = long / 128.0;` (`src/ops.rt:2918`)
  - Warning string `"voxel_size is too fine, 1/128 of the part is used"` (`src/ops.rt:2920`, packed in `src/packed.rt:10`)
- **Surface Net implementation:** `src/ops.rt:2928-3032` — `pub fn remesh(m: &Mesh, size: Real, warn: &mut Vec<String>) -> Result<BoxMesh, Fail>` (default `size == 0` -> `diag / 28.0`; calls `voxel()` at `L2934`, `voxel_sweep()` at `L2715`, `separate_cells()` at `L2803`, `surface_net()` at `L2861`).
- **Shared caller to watch:** `src/blend.rt:178` (`smooth_add` / `smooth_cut` / `smooth_intersect`) also calls `ops::voxel(size, long, warn)` — grid memory scales as `O(dims[0]*dims[1]*dims[2])`.
- **Dispatch & docs/tests:** `src/lang.rt:3845,4043`, `src/spec.txt:138-139`, `bench/test_remesh.py`, `bench/cases/156_remesh.pipe`.

### c) Mesh Primitives & Operations (for `displace()` and `branch()`)
- **Target integration points for `displace()`:**
  - Closest existing implementation: `src/mend.rt:147-174` `pub fn roughen(...) -> BoxMesh` (edge subdivision via `ops::deform_grid()` at `src/ops.rt:2311` + vertex normal displacement via `mend::noise()` at `src/mend.rt:177`).
  - Existing deform pipeline & noise mode: `src/lang.rt:3845` (modifier table) and `src/lang.rt:4044-4110` (`deform("noise", ...)` at `L4073-4083`), `src/ops.rt:2311-2554` (`deform_grid`, `longest_edge`, `deform`, `deform_curve`).
  - Terrain/heightfield noise helpers: `src/mesh.rt:1639` (`terrain_h`), `src/mesh.rt:1668` (`make_terrain`).
  - Existing tests: `bench/test_deform_more.py`, `bench/cases/100_deform_curve.pipe`.
- **Target integration points for `branch()`:**
  - Tubular / swept mesh builders: `src/mesh.rt:1852` (`tube`), `src/mesh.rt:1858` (`circle`), `src/mesh.rt:1900` (`sweep` with per-point radii/scales/twist/caps), `src/mesh.rt:2036` (`skin`), `src/mesh.rt:2232` (`loft_z`).
  - Surface point sampling: `src/mend.rt:184` (`scatter`).
  - Language dispatch: `src/lang.rt:5561` (`primitive()` — `tube` at `L5644`, `sweep` at `L5658`, `arc_tube` at `L5675`) and/or `src/lang.rt:3845` (modifier dispatch if piped onto a parent mesh).
  - Reference examples: `examples/tree.pipe`, `examples/tree_real.pipe`.

### d) `.glb` and `.usdz` Exporters
- **`.glb`:**
  - `src/export.rt:796-1133` — `pub fn glb(...) -> Vec<u8>` (uses `shade()` at `L70`, `weld()` at `L268`, handles instancing, PBR materials/textures, lights, animations/skins).
  - `src/export.rt:1469-1470` — `glb_container()` -> formally verified `kernel/src/lib.rt:154` `pub fn glb(json, bin) -> Option<Vec<u8>>`.
  - CLI dispatch: `src/cli.rt:84,1008,1254`.
  - Tests: `bench/test_formats.py`, `bench/test_check_glb.py`, `bench/test_glb_instances.py`, `bench/test_glb_material_dedupe.py`.
- **`.usdz` / `.usda`:**
  - `src/files.rt:904-952` — `pub fn write(to: usize, parts, unit) -> Result<Vec<u8>, Fail>` (`to == 12` = `usda`, `to == 13` = `usdz`, prepends `model.usda\u{1}` at `L937`, archives via `export::zip(&out, false)` at `L951` / `src/export.rt:484`).
  - CLI format table: `src/cli.rt:84` (`WRITES`).
  - Tests: `bench/test_formats.py`.
