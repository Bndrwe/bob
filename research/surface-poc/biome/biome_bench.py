#!/usr/bin/env python3
"""Bob Procedural Biome Generation (Onda 3B: 0->200m Anti-Pop-In + GPU Physics) 1080p Metal Benchmark & Visual Gate CLI.

Compiles biome_field.slang + ground_interaction.slang + grass_gpu.slang + groundcover_props_gpu.slang
across Metal/SPIR-V/HLSL, builds metallibs, renders 5x 1080p proof shots, benchmarks 60 frames on M4 Pro,
and optionally runs vps-visual-judge. License: MIT / Apache-2.0. Zero external Python dependencies.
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
CACHE_DIR = Path.home() / ".cache" / "bob-biome-bench"
HOST_BIN = CACHE_DIR / "biome_host"
HOST_HASH_FILE = CACHE_DIR / "biome_host.sha256"
HOST_SRC = BIOME_DIR / "biome_host.mm"
HOST_MATH_HDR = BIOME_DIR / "biome_host_math.hpp"
PROPS_HDR = BIOME_DIR / "biome_props_mesh.hpp"
DEFAULT_REF = Path.home() / ".cache" / "bob-refs" / "biome-north-star" / "layer4_biome_complete.jpg"


def _slangc() -> str:
    return shutil.which("slangc") or str(Path.home() / ".local/bin/slangc")


def ensure_biome_host() -> bool:
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    h = hashlib.sha256(HOST_SRC.read_bytes())
    for hdr in (HOST_MATH_HDR, PROPS_HDR, ARENA_DIR / "arena_image.hpp"):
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


def compile_slang_and_metallibs(build_dir: Path, verify_cross_api: bool = True) -> tuple[Path, Path, Path, Path]:
    build_dir.mkdir(parents=True, exist_ok=True)
    sc = _slangc()
    inc = ["-I", str(SURFACE_DIR), "-I", str(MAT_DIR), "-I", str(BIOME_DIR)]
    mods = ["biome_field", "ground_interaction", "grass_gpu", "groundcover_props_gpu"]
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
            ("groundcover_props_gpu", "cs_clear_props_indirect", "compute"),
            ("groundcover_props_gpu", "cs_scatter_props", "compute"),
            ("groundcover_props_gpu", "vs_prop_shadow", "vertex"),
            ("groundcover_props_gpu", "vs_prop", "vertex"),
            ("groundcover_props_gpu", "fs_prop", "fragment"),
        ]
        for m, entry, stage in hlsl_entries:
            cmds.append([sc, str(BIOME_DIR / f"{m}.slang"), *inc, "-target", "hlsl", "-entry", entry, "-stage", stage, "-o", str(build_dir / f"{m}_{entry}.hlsl")])

    for cmd in cmds:
        r = subprocess.run(cmd, capture_output=True, text=True)
        if r.returncode != 0:
            raise RuntimeError(f"Shader build failed ({' '.join(cmd)}):\n{r.stderr}\n{r.stdout}")
    return libs[0], libs[1], libs[2], libs[3]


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
    ap = argparse.ArgumentParser(description="Bob Biome GPU Onda 3B 1080p Metal Benchmark")
    ap.add_argument("--out", type=Path, default=Path("/tmp/bob-runs/biome-w3b/final"))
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
    field_lib, leaves_lib, grass_lib, props_lib = compile_slang_and_metallibs(args.out / "build", verify_cross_api=not args.skip_cross_api)
    compile_s = time.perf_counter() - t_cmp

    r_host = subprocess.run(
        [
            str(HOST_BIN),
            "--field-lib", str(field_lib),
            "--grass-lib", str(grass_lib),
            "--props-lib", str(props_lib),
            "--leaves-lib", str(leaves_lib),
            "--out", str(args.out),
            "--seed", str(args.seed),
            "--wetness", str(args.wetness),
            "--puddle", str(args.puddle),
        ],
        capture_output=True, text=True,
    )
    if r_host.returncode != 0:
        raise RuntimeError(f"biome_host failed:\n{r_host.stderr}\n{r_host.stdout}")

    metrics = json.loads((args.out / "biome_metrics.json").read_text(encoding="utf-8"))
    shots = {
        "pass_e_panorama_200m": str((args.out / "pass_e_panorama_200m.png").resolve()),
        "pass_e_walk_t0": str((args.out / "pass_e_walk_t0.png").resolve()),
        "pass_e_walk_t1": str((args.out / "pass_e_walk_t1.png").resolve()),
        "pass_e_walk_t2": str((args.out / "pass_e_walk_t2.png").resolve()),
        "pass_e_closeup_interaction": str((args.out / "pass_e_closeup_interaction.png").resolve()),
    }
    vps: dict[str, Any] = {}
    if args.run_vps:
        prompts = {
            "pass_e_panorama_200m": "Photorealistic medieval forest cobblestone trail valley panorama from 0m to 200m with lush continuous swaying grass volume at 120m, seamless transition into distant sunlit forest hills with zero bald ring, natural olive ferns, clover mats, and golden-hour atmospheric lighting",
            "pass_e_closeup_interaction": "Photorealistic grazing close-up of medieval forest cobblestone trail with bent grass footprint trail, dry ochre autumn leaves fluttering in the air, natural olive forest ferns with veins, trifoliate clover mats, speckled chestnut mushrooms, and real golden-hour shadows",
        }
        for k, prompt in prompts.items():
            vps[k] = run_vps_judge(Path(shots[k]), prompt, reference=args.reference)

    out = {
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
