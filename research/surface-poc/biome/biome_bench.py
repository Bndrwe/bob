#!/usr/bin/env python3
"""Bob Procedural Biome Generation (Layers 1 + 2 + 3) 1080p Metal Benchmark & Visual Gate CLI.

Compiles biome_field.slang + grass_gpu.slang + groundcover_props_gpu.slang across Metal/SPIR-V/HLSL,
builds metallibs, renders 3x 1080p shots, benchmarks 60 frames on M4 Pro, and optionally runs vps-visual-judge.
License: MIT / Apache-2.0. Zero external Python dependencies.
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
    return shutil.which("slangc") or str(Path.home() / ".local" / "bin" / "slangc")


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


def compile_slang_and_metallibs(build_dir: Path, verify_cross_api: bool = True) -> tuple[Path, Path, Path]:
    build_dir.mkdir(parents=True, exist_ok=True)
    sc = _slangc()
    inc = ["-I", str(SURFACE_DIR), "-I", str(MAT_DIR), "-I", str(BIOME_DIR)]
    field_slang = BIOME_DIR / "biome_field.slang"
    grass_slang = BIOME_DIR / "grass_gpu.slang"
    props_slang = BIOME_DIR / "groundcover_props_gpu.slang"

    field_metal, field_air, field_lib = build_dir / "biome_field.metal", build_dir / "biome_field.air", build_dir / "biome_field.metallib"
    grass_metal, grass_air, grass_lib = build_dir / "grass_gpu.metal", build_dir / "grass_gpu.air", build_dir / "grass_gpu.metallib"
    props_metal, props_air, props_lib = build_dir / "groundcover_props_gpu.metal", build_dir / "groundcover_props_gpu.air", build_dir / "groundcover_props_gpu.metallib"

    cmds: list[list[str]] = [
        [sc, str(field_slang), *inc, "-target", "metal", "-o", str(field_metal)],
        [sc, str(grass_slang), *inc, "-target", "metal", "-o", str(grass_metal)],
        [sc, str(props_slang), *inc, "-target", "metal", "-o", str(props_metal)],
        ["xcrun", "-sdk", "macosx", "metal", "-O2", "-c", str(field_metal), "-o", str(field_air)],
        ["xcrun", "-sdk", "macosx", "metallib", str(field_air), "-o", str(field_lib)],
        ["xcrun", "-sdk", "macosx", "metal", "-O2", "-c", str(grass_metal), "-o", str(grass_air)],
        ["xcrun", "-sdk", "macosx", "metallib", str(grass_air), "-o", str(grass_lib)],
        ["xcrun", "-sdk", "macosx", "metal", "-O2", "-c", str(props_metal), "-o", str(props_air)],
        ["xcrun", "-sdk", "macosx", "metallib", str(props_air), "-o", str(props_lib)],
    ]
    if verify_cross_api:
        cmds += [
            [sc, str(field_slang), *inc, "-target", "spirv", "-o", str(build_dir / "biome_field.spv")],
            [sc, str(field_slang), *inc, "-target", "hlsl", "-entry", "cs_bake_surface_clipmap", "-stage", "compute", "-o", str(build_dir / "biome_field.hlsl")],
            [sc, str(grass_slang), *inc, "-target", "spirv", "-o", str(build_dir / "grass_gpu.spv")],
            [sc, str(grass_slang), *inc, "-target", "hlsl", "-entry", "cs_scatter_grass", "-stage", "compute", "-o", str(build_dir / "grass_cs.hlsl")],
            [sc, str(grass_slang), *inc, "-target", "hlsl", "-entry", "vs_grass_blade", "-stage", "vertex", "-o", str(build_dir / "grass_vs.hlsl")],
            [sc, str(grass_slang), *inc, "-target", "hlsl", "-entry", "fs_grass_blade", "-stage", "fragment", "-o", str(build_dir / "grass_fs.hlsl")],
            [sc, str(props_slang), *inc, "-target", "spirv", "-o", str(build_dir / "groundcover_props_gpu.spv")],
            [sc, str(props_slang), *inc, "-target", "hlsl", "-entry", "cs_clear_props_indirect", "-stage", "compute", "-o", str(build_dir / "props_clear.hlsl")],
            [sc, str(props_slang), *inc, "-target", "hlsl", "-entry", "cs_scatter_props", "-stage", "compute", "-o", str(build_dir / "props_cs.hlsl")],
            [sc, str(props_slang), *inc, "-target", "hlsl", "-entry", "vs_prop_shadow", "-stage", "vertex", "-o", str(build_dir / "props_vs_shd.hlsl")],
            [sc, str(props_slang), *inc, "-target", "hlsl", "-entry", "vs_prop", "-stage", "vertex", "-o", str(build_dir / "props_vs.hlsl")],
            [sc, str(props_slang), *inc, "-target", "hlsl", "-entry", "fs_prop", "-stage", "fragment", "-o", str(build_dir / "props_fs.hlsl")],
        ]
    for cmd in cmds:
        r = subprocess.run(cmd, capture_output=True, text=True)
        if r.returncode != 0:
            raise RuntimeError(f"Shader build failed ({' '.join(cmd)}):\n{r.stderr}\n{r.stdout}")
    return field_lib, grass_lib, props_lib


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
            "flags": data.get("flags") or [],
            "summary": data.get("summary") or data.get("issues"),
        }
    except json.JSONDecodeError:
        return {"available": True, "exit_code": r.returncode, "pass": r.returncode == 0, "raw": r.stdout[:300]}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Bob Biome GPU Layers 1+2+3 1080p Metal Benchmark")
    ap.add_argument("--out", type=Path, default=Path("/tmp/bob-runs/biome-w3a/final"))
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
    field_lib, grass_lib, props_lib = compile_slang_and_metallibs(args.out / "build", verify_cross_api=not args.skip_cross_api)
    compile_s = time.perf_counter() - t_cmp

    r_host = subprocess.run(
        [
            str(HOST_BIN),
            "--field-lib", str(field_lib),
            "--grass-lib", str(grass_lib),
            "--props-lib", str(props_lib),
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
        "pass_c_layer3_props": str((args.out / "pass_c_layer3_props.png").resolve()),
        "pass_d_biome_complete_oblique": str((args.out / "pass_d_biome_complete_oblique.png").resolve()),
        "pass_d_biome_complete_closeup": str((args.out / "pass_d_biome_complete_closeup.png").resolve()),
    }
    vps: dict[str, Any] = {}
    if args.run_vps:
        prompts = {
            "pass_d_biome_complete_oblique": "Photorealistic medieval forest cobblestone trail biome with arching 3D emerald ferns, dense trifoliate clover mats, forest mushrooms, white wildflowers, fallen twigs, loose pebbles, lush procedural grass tufts, mossy stone crevices, and real golden-hour shadows with zero floating props",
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
