#!/usr/bin/env python3
"""Bob Procedural Biome Generation (Onda 4: BiomeRecipe 256B + Alpine Biome #2 + ContactStamp 48B) CLI.

Compiles biome_recipe + biome_field + ground_interaction + grass_gpu + groundcover_props_gpu + biome_props_shading
across Metal/SPIR-V/HLSL, builds metallibs, renders 1080p proof shots for --biome forest|alpine,
benchmarks 60 frames on M4 Pro, and optionally runs vps-visual-judge. License: MIT / Apache-2.0.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import time
from pathlib import Path
from typing import Any

BIOME_DIR = Path(__file__).resolve().parent
SURFACE_DIR = BIOME_DIR.parent
ARENA_DIR = SURFACE_DIR / "arena"
MAT_DIR = SURFACE_DIR / "materials"
MAT_PIPE_DIR = SURFACE_DIR / "mat_pipe"
CACHE_DIR = Path.home() / ".cache" / "bob-biome-bench"
HOST_BIN = CACHE_DIR / "biome_host"
HOST_HASH_FILE = CACHE_DIR / "biome_host.sha256"
HOST_SRC = BIOME_DIR / "biome_host.mm"
HOST_HDRS = (
    BIOME_DIR / "biome_recipe.hpp",
    BIOME_DIR / "biome_host_math.hpp",
    BIOME_DIR / "biome_props_mesh.hpp",
    BIOME_DIR / "biome_natural_mesh.hpp",
    ARENA_DIR / "arena_image.hpp",
)
DEFAULT_REF = Path.home() / ".cache" / "bob-refs" / "biome-north-star" / "layer4_biome_complete.jpg"


def _slangc() -> str:
    return shutil.which("slangc") or str(Path.home() / ".local/bin/slangc")


def ensure_biome_host() -> bool:
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    h = hashlib.sha256(HOST_SRC.read_bytes())
    for hdr in HOST_HDRS:
        if hdr.is_file():
            h.update(hdr.read_bytes())
    want = h.hexdigest()
    if HOST_BIN.is_file() and HOST_HASH_FILE.is_file() and HOST_HASH_FILE.read_text(encoding="utf-8").strip() == want:
        return False
    tmp = CACHE_DIR / f"biome_host.tmp.{os.getpid()}"
    cmd = [
        "clang++", "-std=c++23", "-ObjC++", "-O2", "-Wall", "-Wextra",
        "-I", str(ARENA_DIR), "-I", str(BIOME_DIR), str(HOST_SRC),
        "-framework", "Metal", "-framework", "Foundation",
        "-framework", "CoreGraphics", "-framework", "ImageIO",
        "-framework", "UniformTypeIdentifiers",
        "-o", str(tmp),
    ]
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode != 0:
        tmp.unlink(missing_ok=True)
        raise RuntimeError(f"Failed to compile Metal biome_host:\n{r.stderr}")
    tmp.replace(HOST_BIN)
    HOST_HASH_FILE.write_text(want + "\n", encoding="utf-8")
    return True


def compile_slang_and_metallibs(build_dir: Path, verify_cross_api: bool = True) -> tuple[Path, Path, Path, Path, Path]:
    build_dir.mkdir(parents=True, exist_ok=True)
    sc = _slangc()
    inc = ["-I", str(SURFACE_DIR), "-I", str(MAT_DIR), "-I", str(MAT_PIPE_DIR), "-I", str(BIOME_DIR)]
    mods = ["biome_field", "ground_interaction", "grass_gpu", "groundcover_props_gpu", "biome_props_shading"]
    libs: list[Path] = []
    cmds: list[list[str]] = []

    for m in mods:
        sl = BIOME_DIR / f"{m}.slang"
        mt, air, lib = build_dir / f"{m}.metal", build_dir / f"{m}.air", build_dir / f"{m}.metallib"
        libs.append(lib)
        cmds += [
            [sc, str(sl), *inc, "-target", "metal", "-o", str(mt)],
            ["xcrun", "-sdk", "macosx", "metal", "-O2", "-c", str(mt), "-o", str(air)],
            ["xcrun", "-sdk", "macosx", "metallib", str(air), "-o", str(lib)],
        ]
        if verify_cross_api:
            cmds.append([sc, str(sl), *inc, "-target", "spirv", "-o", str(build_dir / f"{m}.spv")])

    if verify_cross_api:
        hlsl_entries = [
            ("biome_field", "cs_bake_surface_clipmap", "compute"),
            ("ground_interaction", "cs_clear_leaf_indirect", "compute"),
            ("ground_interaction", "cs_init_loose_leaves", "compute"),
            ("ground_interaction", "cs_update_loose_leaves", "compute"),
            ("ground_interaction", "vs_loose_leaf_shadow", "vertex"),
            ("ground_interaction", "vs_loose_leaf", "vertex"),
            ("ground_interaction", "fs_loose_leaf", "fragment"),
            ("grass_gpu", "cs_clear_indirect", "compute"),
            ("grass_gpu", "cs_scatter_grass", "compute"),
            ("grass_gpu", "vs_grass_shadow", "vertex"),
            ("grass_gpu", "vs_grass_blade", "vertex"),
            ("grass_gpu", "fs_grass_blade", "fragment"),
            ("grass_gpu", "vs_ground", "vertex"),
            ("grass_gpu", "fs_ground", "fragment"),
            ("grass_gpu", "vs_sky", "vertex"),
            ("grass_gpu", "fs_sky", "fragment"),
            ("groundcover_props_gpu", "cs_clear_props_indirect", "compute"),
            ("groundcover_props_gpu", "cs_scatter_props", "compute"),
            ("groundcover_props_gpu", "vs_prop_shadow", "vertex"),
            ("groundcover_props_gpu", "vs_prop", "vertex"),
            ("groundcover_props_gpu", "fs_prop", "fragment"),
            ("biome_props_shading", "cs_bake_prop_materials", "compute"),
        ]
        for m, entry, stage in hlsl_entries:
            cmds.append([sc, str(BIOME_DIR / f"{m}.slang"), *inc, "-target", "hlsl", "-entry", entry, "-stage", stage, "-o", str(build_dir / f"{m}_{entry}.hlsl")])

    for cmd in cmds:
        r = subprocess.run(cmd, capture_output=True, text=True)
        if r.returncode != 0:
            raise RuntimeError(f"Shader build failed ({' '.join(cmd)}):\n{r.stderr}\n{r.stdout}")
    return libs[0], libs[1], libs[2], libs[3], libs[4]


def run_vps_judge(image_path: Path, prompt: str, reference: Path | None = None) -> dict[str, Any]:
    vps_bin = Path.home() / ".local" / "bin" / "vps-visual-judge"
    if not vps_bin.is_file():
        return {"available": False}
    cmd = [str(vps_bin), "--image", str(image_path), "--domain", "terrain", "--prompt", prompt, "--deep", "auto", "--json"]
    if reference and reference.is_file():
        cmd += ["--reference", str(reference)]
    r = subprocess.run(cmd, capture_output=True, text=True)
    if not r.stdout.strip():
        return {"available": True, "exit_code": r.returncode, "pass": False, "stderr": r.stderr.strip()}
    try:
        data = json.loads(r.stdout)
        return {
            "available": True,
            "exit_code": r.returncode,
            "pass": (r.returncode == 0 and int(data.get("hard_gate_exit_code", r.returncode)) == 0),
            "composite_0_10": data.get("composite_0_10"),
            "verdict": data.get("verdict"),
            "flags": data.get("deterministic", {}).get("flags") or data.get("blocking_reasons") or [],
            "tiling_peak_ratio": data.get("deterministic", {}).get("tiling_peak_ratio"),
            "summary": data.get("vlm_critic") or data.get("summary"),
        }
    except json.JSONDecodeError:
        return {"available": True, "exit_code": r.returncode, "pass": r.returncode == 0, "raw": r.stdout[:300]}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Bob Biome GPU Onda 4 1080p Metal Benchmark (Data-Driven BiomeRecipe)")
    ap.add_argument("--biome", choices=["forest", "alpine"], default="forest")
    ap.add_argument("--out", type=Path, default=Path("/tmp/bob-runs/biome-w4/final"))
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--wetness", type=float, default=0.62)
    ap.add_argument("--puddle", type=float, default=0.42)
    ap.add_argument("--skip-cross-api", action="store_true")
    ap.add_argument("--run-vps", action="store_true")
    ap.add_argument("--reference", type=Path, default=DEFAULT_REF)
    args = ap.parse_args(argv)

    t0 = time.perf_counter()
    args.out.mkdir(parents=True, exist_ok=True)
    host_rebuilt = ensure_biome_host()
    t_cmp = time.perf_counter()
    field_lib, leaves_lib, grass_lib, props_lib, prop_mat_lib = compile_slang_and_metallibs(args.out / "build", verify_cross_api=not args.skip_cross_api)
    compile_s = time.perf_counter() - t_cmp

    r_host = subprocess.run(
        [
            str(HOST_BIN),
            "--biome", args.biome,
            "--field-lib", str(field_lib),
            "--grass-lib", str(grass_lib),
            "--props-lib", str(props_lib),
            "--leaves-lib", str(leaves_lib),
            "--prop-mat-lib", str(prop_mat_lib),
            "--out", str(args.out),
            "--seed", str(args.seed),
            "--wetness", str(args.wetness),
            "--puddle", str(args.puddle),
        ],
        capture_output=True, text=True,
    )
    if r_host.returncode != 0:
        raise RuntimeError(f"biome_host failed:\n{r_host.stderr}\n{r_host.stdout}")

    metrics = json.loads((args.out / f"biome_metrics_{args.biome}.json").read_text(encoding="utf-8"))
    if args.biome == "alpine":
        shots = {
            "pass_g_alpine_oblique": str((args.out / "pass_g_alpine_oblique.png").resolve()),
            "pass_g_alpine_panorama_200m": str((args.out / "pass_g_alpine_panorama_200m.png").resolve()),
        }
        vps_targets = {
            "pass_g_alpine_oblique": (
                "Photorealistic high-altitude alpine mountain ridge trail with exposed cleaved gray granite rock faces, wind-sculpted alpine snow accumulating only on horizontal ledges and boulder tops (never on vertical cliffs), rocky dirt-gravel trail with meltwater edges, sparse golden dry alpine grass tufts growing only on exposed soil/gravel (never piercing rock or snow), snow-capped granite boulders, weathered dry branches, and crisp boot footprints stamped in the snow under clear alpine daylight",
                None,
            ),
        }
    else:
        shots = {
            "pass_g_forest_recipe": str((args.out / "pass_g_forest_recipe.png").resolve()),
            "pass_g_forest_panorama_200m": str((args.out / "pass_g_forest_panorama_200m.png").resolve()),
        }
        vps_targets = {
            "pass_g_forest_recipe": (
                "Photorealistic medieval forest cobblestone trail biome with moss-topped fallen logs, cleaved granite boulders with lichen and moss, 3-profile grass tufts with golden dry stalks, lanceolate olive forest ferns with dry outer fronds, V-folded clover mats, campanulate mushrooms near logs, sunlit wildflower clusters, and golden-hour forest light",
                args.reference,
            ),
        }

    vps: dict[str, Any] = {}
    if args.run_vps:
        for k, (prompt, ref) in vps_targets.items():
            vps[k] = run_vps_judge(Path(shots[k]), prompt, reference=ref)

    out = {
        "biome": args.biome,
        "wall_time_s": round(time.perf_counter() - t0, 3),
        "compile_time_s": round(compile_s, 3),
        "host_rebuilt": host_rebuilt,
        "metrics": metrics,
        "shots": shots,
        "vps": vps,
    }
    print(json.dumps(out, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
