# ARCHITECTURE.md — Bob Rattle Layer & Compliance Invariants

## 1. System Overview
Bob is written in **Rattle** (`src/*.rt`, `kernel/src/lib.rt`, `heap/`) and compiled to native Rust/Metal/CPU/OptiX binaries via `tools/native/build.py` and `tools/metal/build.py` (no root `Cargo.toml`).

## 2. Layer Boundaries
| Layer | Paths | Role | Allowed Dependencies |
| --- | --- | --- | --- |
| `kernel` | `kernel/src/lib.rt`, `kernel/specs/`, `kernel/proofs/` | Formally proved Rattle contracts (`is_closed`, `edges`, `in_range`, `glb`) | none (`[]`) |
| `src` | `src/*.rt`, `src/render/`, `src/spec.txt` | Core `.pipe` language (`lang.rt`), CLI (`cli.rt`), geometry/CSG/ops/remesh/displace/branch (`mesh.rt`, `csg.rt`, `ops.rt`, `mend.rt`, `blend.rt`), Anti-AI-Slop 3D linter (`lint.rt`), NeDO cloth/soft-body solver (`nedo.rt`), exporters (`export.rt`, `files.rt`), renderer (`render.rt`) | `kernel` |
| `stdlib` | `stdlib/*.pipe` | Reusable AAA architectural/procedural `.pipe` libraries (e.g., `stdlib/arch_aaa.pipe`) | `src` |
| `tools` | `tools/metal/`, `tools/native/`, `tools/gpu/`, `tools/optix/`, `tools/text/`, `tools/nedo/`, `tools/mcp/`, `tools/blender/` | Rattle-to-Rust/Metal/OptiX build backends, packed message generator (`tools/text/pack.py`), CC0 NeDO trainer (`tools/nedo/train_cc0.py`), MCP/live/Blender adapters | `kernel`, `src`, `stdlib` |
| `bench` | `bench/test_*.py`, `bench/fuzz.py`, `bench/cases/*.pipe` | Regression test suites, fuzz corpus, performance benchmarks | `kernel`, `src`, `stdlib`, `tools` |
| `scripts` | `scripts/harness/` | Mechanical harness guards (`guard_scope.py`, `loop_guard.py`, `spec_check.py`) | `tools` |

## 3. Licensing & Asset Compliance Boundary
- **100% MIT / Apache-2.0 / CC0-1.0 only**:
  - Bob core (`src/`, `kernel/`, `stdlib/`, `tools/`, `bench/`): **MIT** (`LICENSE`).
  - NeDO neural cloth/soft-body runtime (`src/nedo.rt`): **Apache-2.0**, zero external ML runtime dependencies, flat `f32` weights (`MAX_NEDO_BYTES = 2 MiB`).
  - NeDO synthetic trainer (`tools/nedo/train_cc0.py`) & generated training data: **CC0-1.0** procedural generation only.
- **Strictly Forbidden**:
  - **0 SMPL / SMPL-X** body models, weights, meshes, or derived parameters.
  - **0 non-commercial, NC, or copyleft (GPL/LGPL/AGPL)** code, datasets, or binary assets.
  - **0 heavy binary assets** (`.glb`, `.fbx`, `.blend`, `.psd`, etc.) committed to Git.

## 4. Operational & CI Invariants
- **0 new GitHub Actions workflows**: `.github/workflows/release.yml` is frozen upstream; never add or rename workflows under `.github/workflows/`. Enforce all checks locally via `.githooks/pre-push` (`<2s`, diff-scoped) and `.codemode/verify.rhai` (`<= 1.5 KB`).
- **Cross-platform (macOS arm64 + Windows x64)**: use `pathlib.Path`, POSIX globs, portable Python launchers, and avoid POSIX-only shell syntax in cross-platform scripts.
- **Rattle `m!("...")` packed strings**: any edit to `m!()` messages in `src/*.rt` requires regenerating `src/packed.rt` via `python3 tools/text/pack.py` (verified by `--check`).
- **File size budget**: new and refactored source files stay `<= 500 LOC` (enforced on diff via `harness-kit invariants --diff-only`; legacy upstream files outside PR scope remain grandfathered until split).

## Layer Rules
The JSON block below is parsed mechanically by `harness-kit invariants`:

<!-- harness:layers
{
  "max_file_loc": 500,
  "layers": {
    "kernel": [],
    "src": ["kernel"],
    "stdlib": ["src"],
    "tools": ["kernel", "src", "stdlib"],
    "bench": ["kernel", "src", "stdlib", "tools"],
    "scripts": ["tools"]
  }
}
-->
